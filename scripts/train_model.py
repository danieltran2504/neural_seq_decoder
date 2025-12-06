import sys, os
root = os.path.abspath(os.path.join(os.path.dirname('/home/danieltran2504/neural_seq_decoder/src/neural_decoder_trainer.py'), "..", "src"))
sys.path.append(root)


modelName = 'softDTW_debug' #note that the params below are from shreeram.py file on bruinlearn -Samantha


args = {}
args['outputDir'] = root + 'outputs/' + modelName
args['datasetPath'] = "/home/danieltran2504/neural_seq_decoder/data/data.pkl" ##you will need to change this for operating on your system
args['seqLen'] = 150
args['maxTimeSeriesLen'] = 1200
args['batchSize'] = 64
args['lrStart'] = 0.005
args['lrEnd'] = 0.002
args['nUnits'] = 256
args['nBatch'] = 10000 #3000
args['nLayers'] = 5
args['seed'] = 0
args['nClasses'] = 40
args['nInputFeatures'] = 256
args['dropout'] = 0.2
args['whiteNoiseSD'] = 0.8
args['constantOffsetSD'] = 0.2
args['gaussianSmoothWidth'] = 2.0
args['strideLen'] = 4
args['kernelLen'] = 32
args['bidirectional'] = False
args['l2_decay'] = 1e-5

#Loss Function Parameters
args['lambda'] = 1.0 #Strength of regularization penalty for predicting sequences less than the target sequence length
args['gamma'] = 0.001 #strength of softmin operator
args['regTemp'] = 1.0 #Temperature of regularization penalty (less than one helps make the regularization penalty more accurate at the start of training)
args['maxPenalty'] = 50.0 #Upper bound on the negative log loss for the deletion path and the substitution/match path for the soft levenshtein loss

args['timeMaskWidth'] = 0.05 # size of mask relative to sequence length
args['timeMaskNum'] = 1 # number of masks per sequence

from neural_decoder.neural_decoder_trainer_softdtw import trainModel

trainModel(args)