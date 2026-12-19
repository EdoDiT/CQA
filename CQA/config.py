import os

RESULTS_DIR = os.environ.get("CQA_RESULTS_DIR", "./saved_models")
DATA_DIR = os.environ.get("CQA_DATA_DIR", "./data")

SAVED_MODELS_FOLDER = {
  "vlgcbm": RESULTS_DIR,
  "lfcbm": RESULTS_DIR,
  "labo": RESULTS_DIR,
  "resnetcbm": RESULTS_DIR,
  "oracle": RESULTS_DIR,
  "argo": RESULTS_DIR,
}

ACTIVATIONS_PATH = {
  "shared": os.path.join(DATA_DIR, "activations") + "/",
  "default": "",  # Save the activation in each of the model folders
}

DATASETS_FOLDER_PATHS = {
  "celeba": os.path.join(DATA_DIR, "celeba"),
  "shapes3d": os.path.join(DATA_DIR, "shapes3d"),
  "cub": os.path.join(DATA_DIR, "cub"),
  "dermamnist": os.path.join(DATA_DIR, "dermamnist"),
}

CONCEPT_SETS = {
  "root": "./data_concepts/",
  "celeba": "./data_concepts/celeba/handmade.txt",
  "shapes3d": "./data_concepts/shapes3d/shapes3d.txt",
  "cub": "./data_concepts/cub/cub.txt",
  "cub_short": "./data_concepts/cub/paper_cub_filtered.txt",
  "dermamnist": "./data_concepts/dermamnist/concepts.txt",
}

LLM_GENERATED_ANNOTATIONS = os.path.join(DATA_DIR, "llava-phi3_annotations")
DINO_GENERATED_ANNOTATIONS = os.path.join(DATA_DIR, "VLG_annotations/new_anno")

CLASSES = {
  'cub': './data_concepts/cub/classes.txt',
  'celeba': './data_concepts/celeba/classes.txt',
  'shapes3d': './data_concepts/shapes3d/classes.txt',
}

LABELS = {
  "celeba": ['male', 'female'],
  "cifar10": ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
  "shapes3d": ['red pill', 'not a red pill'],
  "cub": list(range(200)),
  "dermamnist": list(range(2)),
}

def folder_naming_convention(args):
  ''' Descriptive naming convention for saved model folders '''
  bb = getattr(args, 'backbone', '').replace('/', '')
  if args.model == 'lfcbm':
    lam = getattr(args, 'grad_lambda', 0.0) or 0.0
    steps = getattr(args, 'proj_steps', 1000)
    variant = f"grad{lam:g}" if lam > 0 else "vanilla"
    prefix = f"lfcbm_{variant}_{bb}_steps{steps}"
  elif args.model == 'resnetcbm':
    lam = getattr(args, 'grad_lambda', 0.0) or 0.0
    ep = getattr(args, 'n_epochs', 20)
    prefix = f"regular_cbm_grad{lam:g}_{bb}_ep{ep}" if lam > 0 else f"regular_cbm_{bb}_ep{ep}"
  else:
    prefix = args.model
  return f"{prefix}_{args.dataset}_{args.date}_{args.time}_SEED={args.seed}"

METRICS = ['label_accuracy', 'label_f1','disentanglement', 'concept_accuracy', 'avg_concept_accuracy', 'avg_concept_f1', 'ois', 'leakage',
           'avg_concept_auc','concept_auc']

'''#####################################
   ###       AVAILABLE METRICS       ###
   #####################################

    LABEL RELATED:
    - label_accuracy
    - label_f1

    CONCEPT RELATED:
    - avg_concept_accuracy
    - avg_concept_f1
    - concept_accuracy
    - concept_f1
    - concept_classification_reports
    
    DCI RELATED:
    - disentanglement
    - completeness
'''

REQUIRES_SIGMOID = ['labo', 'lfcbm']

SPLIT_INDEXES = {
  'cub_train':[0,4796],
  'cub_val':[0,1198],
  'shapes3d_train':[0,48000],
  'shapes3d_val':[0,5000],
  'celeba_train':[25000,50000],
  'celeba_val':[0,5000],
}

# Put here the datasets you have implemented that do not have concepts
CONCEPTS_NOT_AVAILABLE = ["cifar10", "cifar100"]
