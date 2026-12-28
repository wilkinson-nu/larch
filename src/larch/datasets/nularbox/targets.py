## Currently there's only a single target for the probes/supervised training. But could add more and include a dictionary so it can be selected with an argument...

LABEL_GROUPS = ("particle_truth", "particle_visible")

MULTIPLICITY_TARGETS = {
    'nproton':   {'weight': 1.0, 'cap': 3},
    'nneutron':  {'weight': 1.0, 'cap': 3},  # This is a breaking change, added because it can find detached deposits
    'npipm':     {'weight': 1.0, 'cap': 2},
    'npi0':      {'weight': 1.0, 'cap': 2},
    'nem':       {'weight': 1.0, 'cap': 2},
    'ncluster':  {'weight': 1.0, 'cap': 3},
    'nlambda0':  {'weight': 5.0, 'cap': 1},  # upweight rare events
    'nkapm':     {'weight': 5.0, 'cap': 1},  # upweight rare events    
    'nka0':      {'weight': 5.0, 'cap': 1},  # upweight rare events    
    'ncharged':  {'weight': 1.0, 'cap': 5},
}


for cfg in MULTIPLICITY_TARGETS.values():
    cfg["n_classes"] = cfg["cap"] + 1

def label_clamp(targets):
    return {name: cfg["cap"] for name, cfg in targets.items()}


def make_targets(**targets):
    return {k: {'weight': w, 'cap': c, 'n_classes': c + 1} for k, (w, c) in targets.items()}

## (weight, cap): for the event-level targets
EVENT_TARGETS = make_targets(
    nmichel=(1.0, 3),
    nvtx_att_100mev=(1.0, 3),
    nvtx_det_100mev=(1.0, 3),
)

## Some versioning to avoid breaking changes... maybe
PROBE_SETS = {"v1": {group: MULTIPLICITY_TARGETS for group in LABEL_GROUPS}}
PROBE_SETS["v2"] = {**PROBE_SETS["v1"], "event": EVENT_TARGETS}
