import os
import pickle
import time
import gc

from edit_distance import SequenceMatcher
import hydra
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import torch.nn.functional as F

import sys
root = "/home/danieltran2504/neural_seq_decoder/" ##you will need to change this for operating on your system
sys.path.append(root)

from .model import GRUDecoder
from .dataset import SpeechDataset
from src.Loss.sdtw_levenshtein import batched_soft_edit_distance
from src.Loss.regularization import sequence_length_regularization
from src.Mask.randomMask import time_mask


def getDatasetLoaders(
    datasetName,
    batchSize,
):
    with open(datasetName, "rb") as handle:
        loadedData = pickle.load(handle)

    def _padding(batch):
        X, y, X_lens, y_lens, days = zip(*batch)
        X_padded = pad_sequence(X, batch_first=True, padding_value=0)
        y_padded = pad_sequence(y, batch_first=True, padding_value=0)

        return (
            X_padded,
            y_padded,
            torch.stack(X_lens),
            torch.stack(y_lens),
            torch.stack(days),
        )

    train_ds = SpeechDataset(loadedData["train"], transform=None)
    test_ds = SpeechDataset(loadedData["test"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batchSize,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=_padding,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batchSize,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=_padding,
    )

    return train_loader, test_loader, loadedData

def trainModel(args):
    os.makedirs(args["outputDir"], exist_ok=True)
    torch.manual_seed(args["seed"])
    np.random.seed(args["seed"])
    device = "cuda"

    with open(args["outputDir"] + "/args.pkl", "wb") as file:
        pickle.dump(args, file)

    trainLoader, testLoader, loadedData = getDatasetLoaders(
        args["datasetPath"],
        args["batchSize"],
    )

    model = GRUDecoder(
        neural_dim=args["nInputFeatures"],
        n_classes=args["nClasses"],
        hidden_dim=args["nUnits"],
        layer_dim=args["nLayers"],
        nDays=len(loadedData["train"]),
        dropout=args["dropout"],
        device=device,
        strideLen=args["strideLen"],
        kernelLen=args["kernelLen"],
        gaussianSmoothWidth=args["gaussianSmoothWidth"],
        bidirectional=args["bidirectional"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args["lrStart"],
        betas=(0.9, 0.999),
        eps=0.1,
        weight_decay=args["l2_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=args["lrEnd"] / args["lrStart"],
        total_iters=args["nBatch"],
    )

    # --train--
    testLoss = []
    testCER = []
    startTime = time.time()
    for batch in range(args["nBatch"]):
        model.train()
        X, y, X_len, y_len, dayIdx = next(iter(trainLoader))
        X, y, X_len, y_len, dayIdx = (
            X.to(device),
            y.to(device),
            X_len.to(device),
            y_len.to(device),
            dayIdx.to(device),
        )
        adjustedLens = ((X_len - model.kernelLen) / model.strideLen).to(torch.int32)

        if args["timeMaskWidth"] > 0:
            X = time_mask(X, X_len, args["timeMaskWidth"], args["timeMaskNum"])

        # Noise augmentation is faster on GPU
        if args["whiteNoiseSD"] > 0:
            X += torch.randn(X.shape, device=device) * args["whiteNoiseSD"]

        if args["constantOffsetSD"] > 0:
            X += (
                torch.randn([X.shape[0], 1, X.shape[2]], device=device)
                * args["constantOffsetSD"]
            )

        # Compute prediction error
        pred = model.forward(X, dayIdx)
        
        #Calculate Loss
        loss_levenshtein = batched_soft_edit_distance(F.log_softmax(pred, dim = -1), adjustedLens, y, y_len, gamma = args["gamma"], maxNLLPenalty = args["maxPenalty"])/y_len
        loss_reg = sequence_length_regularization(F.log_softmax(pred/args["regTemp"], dim = -1), y_len)*args["lambda"]
        loss = loss_levenshtein + loss_reg
        loss = torch.mean(loss)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        #explicitly clear all tensors from this batch
        del loss, pred, X, y, X_len, y_len, dayIdx
        gc.collect()
        
        #Empty the cache every 10 batches
        if batch % 10 == 0: 
            torch.cuda.empty_cache()

        # Eval
        if batch % 100 == 0: 
            with torch.no_grad():
                model.eval()
                allLoss = []
                allLeven = []
                allReg = []
                total_edit_distance = 0
                total_seq_length = 0
                val_idx = 0
                for X, y, X_len, y_len, testDayIdx in testLoader:
                    X, y, X_len, y_len, testDayIdx = (
                        X.to(device),
                        y.to(device),
                        X_len.to(device),
                        y_len.to(device),
                        testDayIdx.to(device),
                    )
                    adjustedLens = ((X_len - model.kernelLen) / model.strideLen).to(
                        torch.int32
                    )

                    pred = model.forward(X, testDayIdx)
                    
                    #Calculate Loss
                    loss_levenshtein = batched_soft_edit_distance(F.log_softmax(pred, dim = -1), adjustedLens, y, y_len, gamma = args["gamma"], maxNLLPenalty = args['maxPenalty'])/y_len
                    loss_reg = sequence_length_regularization(F.log_softmax(pred/args['regTemp'], dim = -1), y_len)*args["lambda"]
                    loss = loss_levenshtein + loss_reg
                    loss = torch.mean(loss)

                    allLoss.append(loss.item())
                    allLeven.append(torch.mean(loss_levenshtein).item())
                    allReg.append(torch.mean(loss_reg).item())

                    for iterIdx in range(pred.shape[0]):
                        decodedSeq = torch.argmax(pred, dim = -1)
                        decodedSeq = decodedSeq[iterIdx, 0 : adjustedLens[iterIdx]]

                        if iterIdx == 0 and val_idx == 0:
                            print("Sample Decoded Sequence prior to removing blank tokens:")
                            print(decodedSeq)
            
                        decodedSeq = decodedSeq[decodedSeq.nonzero(as_tuple=True)]
                        decodedSeq = decodedSeq.cpu().numpy()
                    
                        trueSeq = np.array(
                            y[iterIdx][0 : y_len[iterIdx]].cpu()
                        )

                        if iterIdx ==  0 and val_idx == 0: 
                            print("Sample Decoded Sequence:", decodedSeq)
                            print("Sample True Sequence:", trueSeq)

                        matcher = SequenceMatcher(
                            a=trueSeq.tolist(), b=decodedSeq.tolist()
                        )
                        total_edit_distance += matcher.distance()
                        total_seq_length += len(trueSeq)
                    val_idx += 1

                avgDayLoss = np.sum(allLoss) / len(testLoader) 
                avgLeven = np.mean(allLeven)
                avgReg = np.mean(allReg)
                cer = total_edit_distance / total_seq_length

                endTime = time.time()
                print(
                    f"batch {batch}, Total loss: {avgDayLoss:>7f}, Leven loss: {avgLeven:>7f}, Reg loss: {avgReg:>7f}, cer: {cer:>7f}, time/batch: {(endTime - startTime)/100:>7.3f} \n"
                )
                startTime = time.time()

            if len(testCER) > 0 and cer < np.min(testCER):
                torch.save(model.state_dict(), args["outputDir"] + "/modelWeights.pkl")
            testLoss.append(avgDayLoss)
            testCER.append(cer)

            tStats = {}
            tStats["testLoss"] = np.array(testLoss)
            tStats["testCER"] = np.array(testCER)

            with open(args["outputDir"] + "/trainingStats.pkl", "wb") as file:
                pickle.dump(tStats, file)
            


def loadModel(modelDir, nInputLayers=24, device="cuda"):
    modelWeightPath = modelDir + "/modelWeights"
    with open(modelDir + "/args", "rb") as handle:
        args = pickle.load(handle)

    model = GRUDecoder(
        neural_dim=args["nInputFeatures"],
        n_classes=args["nClasses"],
        hidden_dim=args["nUnits"],
        layer_dim=args["nLayers"],
        nDays=nInputLayers,
        dropout=args["dropout"],
        device=device,
        strideLen=args["strideLen"],
        kernelLen=args["kernelLen"],
        gaussianSmoothWidth=args["gaussianSmoothWidth"],
        bidirectional=args["bidirectional"],
    ).to(device)

    model.load_state_dict(torch.load(modelWeightPath, map_location=device))
    return model


@hydra.main(version_base="1.1", config_path="conf", config_name="config")
def main(cfg):
    cfg.outputDir = os.getcwd()
    trainModel(cfg)

if __name__ == "__main__":
    main()