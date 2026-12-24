import os
import ROOT
from collections import defaultdict
from glob import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.sparse import coo_matrix
import json
import argparse
import matplotlib.patches as patches
from collections import Counter

from larch.datasets.nularbox.truth_labels import PARTICLE_STACK_DTYPE, EVENT_LABEL_DTYPE, CCTopology, Topology, Mode


## TODO: look at more "event shape" variables --> probably only interesting for 3D

## This is not something to be taken lightly as it will dump out an image for every event...
make_plots = False

## For assessing containment
NEUTRAL_PDGS = {22, 111, 130, 310, 311, 2112, 3122, 3212, 3322}

## What can leave a track?
TRACK_PDGS = {13, 211, 321, 2212, 3112, 3222, 3312, 3334}

def is_track(pdg):
    return abs(pdg) in TRACK_PDGS or abs(pdg) > 1000000000

## Extract event segments into numpy arrays to vectorize the loops
def extract_segments(event):
    p0, p1, E, contrib, prim = [], [], [], [], []

    ## Loop over detectoe segments
    ## seg[0] is the detector volume (named according to the gdml file tag)
    ## seg[1] is an array of segments in the volume
    for _, segs in event.SegmentDetectors:
        for s in segs:

            ## Only care about segments which deposit energy
            e = float(s.GetEnergyDeposit())
            if e <= 0.0: continue

            ## Keep basic info about the event
            a, b = s.GetStart(), s.GetStop()
            p0.append((a.X(), a.Y(), a.Z(), a.T()))
            p1.append((b.X(), b.Y(), b.Z(), b.T()))
            E.append(e)

            ## Get the truth trajectory ID that is the primary contributor to this segment
            ## (Multiple particles can deposit energy at the same point in space, hence the ambiguity)
            c = s.GetContributors()
            contrib.append(int(c[0]) if len(c) else -1)            
            prim.append(int(s.GetPrimaryId()))

    ## Collapse the position arrays to be more sensible
    p0 = np.asarray(p0, np.float64).reshape(-1, 4)
    p1 = np.asarray(p1, np.float64).reshape(-1, 4)
    return {
        "p0": p0[:, :3].copy(), "p1": p1[:, :3].copy(),
        "t0": p0[:, 3].copy(),  "t1": p1[:, 3].copy(),
        "E": np.asarray(E, np.float64),
        "contrib": np.asarray(contrib, np.int64),
        "prim": np.asarray(prim, np.int64),
    }

## Return a dictionary of masks which attribute segments to trajectories
## based on their primary contributor
def get_excluded_masks(event, low_energy_cut=10.0, min_gap=20.0):
    trajs = event.Trajectories
    n = len(trajs)
    neutron = np.zeros(n, bool)
    lowe = np.zeros(n, bool)
    detached = np.zeros(n, bool)
    pdgs = np.zeros(n, np.int64)
    start = np.zeros((n, 3))
    
    for i, traj in enumerate(trajs):
        if int(traj.GetTrackId()) != i:
            raise RuntimeError(f"TrackId {traj.GetTrackId()} != index {i}")
        parent = int(traj.GetParentId())
        if parent >= i:
            raise RuntimeError(f"Parent {parent} does not precede child {i}")
        pdg = int(traj.GetPDGCode())
        mom = traj.GetInitialMomentum()

        ## Is this trajectory a child?
        inherit = parent >= 0

        pdgs[i] = pdg
        pos = traj.Points[0].GetPosition()
        start[i] = pos.X(), pos.Y(), pos.Z()
        
        ## Neutrons and descendents
        neutron[i] = abs(pdg) == 2112 or (inherit and neutron[parent])

        ## Remove very low energy fluff
        energy = mom.E() - mom.M()
        lowe[i] = energy < low_energy_cut

        ## Showers, and anything a neutral produced after a visible gap
        from_gap = (inherit and abs(pdgs[parent]) in NEUTRAL_PDGS and
                    np.linalg.norm(start[i] - start[parent]) > min_gap)
        detached[i] = pdg == 22 or from_gap or (inherit and detached[parent])
        
    return {
        "neutron": neutron,
        "lowe": lowe,
        "detached": detached,
        "all": neutron | lowe
    }

## Apply trajectory based masks to the segments
def flag_segments(seg, masks):
    c = seg["contrib"]
    n_traj = len(masks["all"])
    if np.any(c >= n_traj):
        raise RuntimeError("Segment contributor ID beyond trajectory list")
    valid = c >= 0
    for key, m in masks.items():
        f = np.zeros(len(c), bool)
        f[valid] = m[c[valid]]
        seg["excl_" + key] = f

        
def get_mode(code):

    is_cc = "[CC]" in code
    is_dis = "DIS" in code
    is_res = "RES" in code
    is_2p2h = "MEC" in code
    is_qe = "QES" in code
    is_coh = "COH" in code
    is_imd = "IMD" in code
    is_nuee = "NuEEL" in code
    
    if is_dis:
        if is_cc: return Mode.CCDIS
        else: return Mode.NCDIS
    elif is_res:
        if is_cc: return Mode.CCRES
        else: return Mode.NCRES
    elif is_2p2h:
        if is_cc: return Mode.CC2p2h
        else: return Mode.NC2p2h
    elif is_qe:
        if is_cc: return Mode.CCQE
        else: return Mode.NCQE
    elif is_coh:
        if is_cc: return Mode.CCCOH
        else: return Mode.NCCOH
    elif is_imd:
        return Mode.IMD
    elif is_nuee:
        return Mode.NUEE

    print("Found unparseable code:", code)
    return Mode.NONE 

def get_topology(part, cc):

    if part["nlambda0"]+part["nkapm"]+part["nka0"]+part['nantiprot']+part['nantineut'] > 0:
        if cc: return Topology.CCOther
        else: return Topology.NCOther
    if part["npipm"]+part["npi0"]>2:
        if cc: return Topology.CCNpi
        else: return Topology.NCNpi        
    if part["npipm"]+part["npi0"]>1:
        if cc: return Topology.CC2pi
        else: return Topology.NC2pi
    if part["npipm"]+part["npi0"]==0:
        if cc: return Topology.CC0pi
        else: return Topology.NC0pi
    if part["npipm"] == 1 and part["npi0"]==0:
        if cc: return Topology.CC1pipm
        else: return Topology.NC1pipm
    if part["npipm"] == 0 and part["npi0"]==1:
        if cc: return Topology.CC1pi0
        else: return Topology.NC1pi0

    return Topology.NONE

def get_cctopology(part, cc):

    ## Shortcut NC events
    if not cc: return CCTopology.NC

    ## Remove any complex events
    if part["nlambda0"]+part["nkapm"]+part["nka0"]+part['nantiprot']+part['nantineut'] > 0:
        return CCTopology.CCOther

    ## Everything else should be some combination of pions and protons
    if part["npipm"] == 0 and part["npi0"] == 0:
        if part["nproton"] == 0:
            return CCTopology.CC0pi0p
        elif  part["nproton"] == 1:
            return CCTopology.CC0pi1p
        else:
            return CCTopology.CC0piNp
    elif part["npipm"] == 1 and part["npi0"] == 0:
        if part["nproton"] == 0:
            return CCTopology.CC1pipm0pi0_0p
        elif  part["nproton"] == 1:
            return CCTopology.CC1pipm0pi0_1p
        else:
            return CCTopology.CC1pipm0pi0_Np
    elif part["npipm"] > 1 and part["npi0"] == 0:
        if part["nproton"] == 0:
            return CCTopology.CCNpipm0pi0_0p
        elif  part["nproton"] == 1:
            return CCTopology.CCNpipm0pi0_1p
        else:
            return CCTopology.CCNpipm0pi0_Np
    elif part["npipm"] == 0 and part["npi0"] == 1:
        if part["nproton"] == 0:
            return CCTopology.CC0pipm1pi0_0p
        elif  part["nproton"] == 1:
            return CCTopology.CC0pipm1pi0_1p
        else:
            return CCTopology.CC0pipm1pi0_Np        
    elif part["npipm"] == 0 and part["npi0"] > 1:
        if part["nproton"] == 0:
            return CCTopology.CC0pipmNpi0_0p
        elif  part["nproton"] == 1:
            return CCTopology.CC0pipmNpi0_1p
        else:
            return CCTopology.CC0pipmNpi0_Np
    else:
        if part["nproton"] == 0:
            return CCTopology.CCmixedpi_0p
        elif  part["nproton"] == 1:
            return CCTopology.CCmixedpi_1p
        else:
            return CCTopology.CCmixedpi_Np

    return CCTopology.NONE


def get_neutrino_4mom(groo_event):
    
    ## Loop over the particles in GENIE's stack
    ## I think the neutrino is always position 0...
    for p in range(groo_event.StdHepN):

        ## Look for the particle status
        ## 0 is initial state, 1 is final, check the GENIE docs for others
        if groo_event.StdHepStatus[p] != 0: continue

        ## Check for a neutrino (any flavor)
        if abs(groo_event.StdHepPdg[p]) not in [12, 14, 16]: continue

        return ROOT.TLorentzVector(groo_event.StdHepP4[p*4 + 0]*1000,
                                   groo_event.StdHepP4[p*4 + 1]*1000,
                                   groo_event.StdHepP4[p*4 + 2]*1000,
                                   groo_event.StdHepP4[p*4 + 3]*1000)
    ## Should never happen...
    return None

## Assuming a well ordered stack... check this is the case for other GENIE versions
def is_ccinc(pdg_list):
    if abs(pdg_list[0]) in [12, 14, 16]: return False
    return True

def check_unrecognized_pdgs(pdgs):
    recognized = {
        12, 14, 16,
        -12, -14, -16,
        2212, -2212,
        2112, -2112,
        211, -211, 111,
        321, -321,
        130, 310, 311, -311,
        22, 11, -11, 13, -13,
        3122, -3122,
        1000010020,  # deuteron
        1000010030,  # tritium
        1000020030,  # helium-3
        1000020040,  # alpha
        1000180400,  # argon remnant
    }

    remaining = [
        pdg for pdg in pdgs
        if pdg not in recognized
        and not (1000020060 <= pdg < 1000180400)
    ]

    if remaining:
        print("Remaining PDG list:", remaining)
        

## Create a PARTICLE_STACK_DTYPE record
def get_particle_counts(pdg_list):

    result = np.zeros((), dtype=PARTICLE_STACK_DTYPE)
    counts = Counter(pdg_list)

    result["nproton"]   = counts[2212]
    result["nantiprot"] = counts[-2212]
    result["nneutron"]  = counts[2112]
    result["nantineut"] = counts[-2112]
    result["npip"] = counts[211]
    result["npim"] = counts[-211]
    result["npi0"] = counts[111]
    result["nkap"] = counts[321]
    result["nkam"] = counts[-321]
    result["nka0"] = sum(counts[pdg] for pdg in (130, 310, 311, -311))
    result["ngamma"] = counts[22]
    result["nepm"] = counts[11] + counts[-11]
    result["nmuon"] = counts[13] + counts[-13]
    result["nlambda0"] = counts[3122] + counts[-3122]
    result["ndeuteron"] = counts[1000010020]
    result["ntritium"]  = counts[1000010030]
    result["nhelium3"]  = counts[1000020030]
    result["nalpha"]    = counts[1000020040]
    result["nnuclfrag"] = sum(count for pdg, count in counts.items() if 1000020060 <= pdg < 1000180400)

    ## Compound counts
    result["npipm"] = result["npip"] + result["npim"]
    result["nkapm"] = result["nkap"] + result["nkam"]
    result["nem"] = result["nepm"] + result["ngamma"]
    result["ncharged"] = result["nproton"] + result["npipm"] + result["nkapm"] + result["nmuon"]
    result["ncluster"] = result["ndeuteron"] + result["ntritium"] + result["nhelium3"] + result["nalpha"] + result["nnuclfrag"]

    return result


def get_event_features(vertex,
                       groo,
                       particle_truth,
                       particle_visible,
                       deposition_features):
    event_labels = np.zeros((), dtype=EVENT_LABEL_DTYPE)

    particles = list(vertex.Particles)
    pdg_list = [int(particle.GetPDGCode()) for particle in particles]

    nu_4mom = get_neutrino_4mom(groo)
    outgoing_4mom = particles[0].GetMomentum()


    cc = is_ccinc(pdg_list)
    event_labels["cc"] = cc
    event_labels["enu"] = nu_4mom.E() / 1000.0
    event_labels["q0"] = (nu_4mom.E() - outgoing_4mom.E()) / 1000.0
    event_labels["mode"] = np.int8(get_mode(str(groo.EvtCode)).value)

    # Derived particle-topology labels
    event_labels["topology_truth"] = np.int8(get_topology(particle_truth, cc).value)
    event_labels["topology_visible"] = np.int8(get_topology(particle_visible, cc).value)
    event_labels["cctopology_truth"] = np.int8(get_cctopology(particle_truth, cc).value)
    event_labels["cctopology_visible"] = np.int8(get_cctopology(particle_visible, cc).value)

    # Energy deposited in spheres around the true vertex
    edep = deposition_features["edep_inside"]
    event_labels["edep_5mm"] = np.float32(edep[5.0])
    event_labels["edep_10mm"] = np.float32(edep[10.0])
    event_labels["edep_20mm"] = np.float32(edep[20.0])   
    event_labels["edep_50mm"] = np.float32(edep[50.0])
    
    return event_labels


## Check whether: the muon exits the volume of interest, and (optionally) whether it exits downstream (+z)
def exiting_muon(seg, muon_id, bbox, downstream=False):
    lo, hi = bbox

    ## Get a segments which come from the provided muon ID
    sel = np.flatnonzero(seg["contrib"] == muon_id)
    if sel.size == 0: return False
    sel = sel[np.argsort(seg["t0"][sel], kind="stable")]
    p0, p1 = seg["p0"][sel], seg["p1"][sel]

    ## if none of the segments start or end outside, the muon didn't leave the box
    outside = np.any((p1 < lo) | (p1 > hi), axis=1)
    if not outside.any(): return False

    ## If exiting downstream isn't required, already done
    if not downstream: return True

    ## First segment whose stop point leaves the box
    a, b = p0[np.argmax(outside)], p1[np.argmax(outside)]

    ## Check whether the muon exited through a side or upstream face and ended upstream of the downstream face
    if b[2] <= hi[2]: return False

    ## Check that the segment point outside the box intersects with the face
    dz = b[2] - a[2]
    t = np.clip((hi[2] - a[2]) / dz, 0.0, 1.0) if dz > 0 else 0.0
    x, y = a[:2] + t * (b[:2] - a[:2])
    return lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]


## Check whether all hadronic activity is within the box
## (excluding neutrons, low energy junk or anything produced with a visible gap)
def hadron_contained_cut(seg, muon_id, bbox):

    ## Corners of the box of interest
    lo, hi = bbox

    ## Ignore any primary segments from the muon and any which have been flagged to be ignored
    keep = (seg["prim"] != muon_id) & ~seg["excl_all"] & ~seg["excl_detached"]

    ## Check for any remaining segment start/stop points output the box
    for key in ("p1", "p0"):
        pts = seg[key][keep]
        if np.any((pts < lo) | (pts > hi)):
            return False
    return True


## Energy deposited within a spherical volume (for vertex activity)
## Defaults to assuming the vertex is always centered on (0,0,0)
def sphere_fraction(p0, p1, r, c=np.zeros(3)):
    d, q = p1 - p0, p0 - c
    a = np.einsum("ij,ij->i", d, d)
    b = 2.0 * np.einsum("ij,ij->i", q, d)
    cc = np.einsum("ij,ij->i", q, q) - r * r
    disc = b * b - 4.0 * a * cc
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sqrt(np.maximum(disc, 0.0))
        t0, t1 = (-b - s) / (2 * a), (-b + s) / (2 * a)
        frac = np.clip(np.minimum(t1, 1.0) - np.maximum(t0, 0.0), 0.0, 1.0)
        frac = np.where(disc < 0, 0.0, frac)
    return np.where(a <= 0, (cc <= 0).astype(float), frac)


## Calculates the deposited energy n vertex-centered spheres
## and the set of primary ids which escape each
def get_deposition_features(seg,
                            vertex_radii=(5.0, 10.0, 20.0, 50.0),
                            visible_radius=20.0,
                            visible_min_edep=0.1,
                            vertex_position=(0, 0, 0)):
    c = np.asarray(vertex_position, np.float64)
    p0, p1, E = seg["p0"], seg["p1"], seg["E"]

    edep_inside = {float(r): float(np.sum(E * sphere_fraction(p0, p1, float(r), c)))
                   for r in vertex_radii}

    ## When deciding whether a primary is visible, do not include detached energy or excluded products from the assessment
    keep = (seg["contrib"] >= 0) & ~seg["excl_all"] & ~seg["excl_detached"]
    
    frac_out = 1.0 - sphere_fraction(p0[keep], p1[keep], visible_radius, c)
    ids, inv = np.unique(seg["prim"][keep], return_inverse=True)
    sums = np.bincount(inv.ravel(), weights=E[keep] * frac_out, minlength=len(ids))

    return {
        "edep_inside": edep_inside,
        "primary_edep_outside": dict(zip(ids.tolist(), sums.tolist())),
        "visible_primary_ids": set(ids[sums > visible_min_edep].tolist()),
    }

## Clip all segments outside the box of interest
def clip_to_box(p0, p1, E, lo, hi):
    d = p1 - p0
    t0, t1 = np.zeros(len(p0)), np.ones(len(p0))
    for ax in range(3):
        par = d[:, ax] == 0
        inside = (p0[:, ax] >= lo[ax]) & (p0[:, ax] <= hi[ax])
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (lo[ax] - p0[:, ax]) / d[:, ax]
            tb = (hi[ax] - p0[:, ax]) / d[:, ax]
        tmin = np.where(par, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb))
        tmax = np.where(par, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb))
        t0, t1 = np.maximum(t0, tmin), np.minimum(t1, tmax)

    ## Only drop segments once all three axes have been checked
    keep = t1 > t0
    t0, t1 = t0[keep], t1[keep]
    dk = d[keep]
    return p0[keep] + t0[:, None] * dk, p0[keep] + t1[:, None] * dk, E[keep] * (t1 - t0)

def dda(p0, p1, E, origin, vs, out_idx, out_val):
    """
    Split each segment's energy between the voxels it passes through.

    p0, p1  : (N, 3) segment start and end points [mm]
    E       : (N,) segment energies
    origin  : (3,) position of the lower corner of voxel (0, 0, 0) [mm]
    vs      : (3,) voxel size [mm]
    out_idx : (cap, 3) output buffer, filled with voxel indices
    out_val : (cap,) output buffer, filled with energies

    Returns the number of entries filled, or -1 if the buffers are too small.
    A voxel can appear more than once; the caller sums the duplicates.
    """
    ## next free slot in the output buffers
    n = 0                       
    cap = out_idx.shape[0]

    for s in range(p0.shape[0]):
        d = p1[s] - p0[s]

        ## Voxel containing the start point
        voxel = np.floor((p0[s] - origin) / vs).astype(np.int64)

        ## Zero-length segment: all of the energy goes in one voxel
        if (d * d).sum() == 0.0:
            if n >= cap: return -1
            out_idx[n] = voxel
            out_val[n] = E[s]
            n += 1
            continue

        ## Direction to move in voxel index along each axis: -1, 0 or +1
        step = np.sign(d).astype(np.int64)

        ## t_next[i]: value of t at which we next cross a boundary on axis i
        ## t_step[i]: change in t needed to cross one whole voxel on axis i
        ## Both stay infinite if the segment doesn't move along that axis
        t_next = np.full(3, np.inf)
        t_step = np.full(3, np.inf)

        for i in range(3):
            if d[i] != 0.0:
                ## Moving up, we first hit the voxel's upper face (index + 1)
                ## Moving down, we first hit its lower face (index)
                face = voxel[i] + (1 if step[i] > 0 else 0)
                boundary = origin[i] + face * vs[i]

                t_next[i] = (boundary - p0[s, i]) / d[i]
                t_step[i] = vs[i] / abs(d[i])

        ## Walk along the segment, one voxel at a time
        t = 0.0
        while True:
            ## We leave this voxel at the nearest boundary on any axis,
            ## or stop at the end of the segment if that comes first
            t_exit = min(t_next.min(), 1.0)

            ## (t_exit - t) is the fraction of the segment in this voxel
            ## Skip zero fractions, e.g. when starting exactly on a face
            if t_exit > t:
                if n >= cap: return -1
                out_idx[n] = voxel
                out_val[n] = E[s] * (t_exit - t)
                n += 1

            ## Reached the end of the segment
            if t_exit >= 1.0: break

            ## Move to the next voxel. Crossing an edge or corner means
            ## hitting several boundaries at once, so check every axis
            for i in range(3):
                if abs(t_next[i] - t_exit) < 1e-10:
                    voxel[i] += step[i]
                    t_next[i] += t_step[i]

            t = t_exit

    return n

def get_3D_image_from_event(seg, origin, voxel_size, img_lo, img_hi):
    """
    Turn an event's segments into a sparse 3D image.

    seg            : segment dict from extract_segments
    origin         : (3,) position of the lower corner of voxel (0, 0, 0) [mm]
    voxel_size     : (3,) voxel size [mm]
    img_lo, img_hi : (3,) lower and upper corners of the image [mm]

    Returns:
    coords : (M, 3) voxel indices, one row per hit voxel
    values : (M,) total energy in each of those voxels

    Indices are relative to origin, so they can be negative. The event loop
    shifts them to start at 0.
    """

    ## Cut away any part of a segment outside the image, scaling its energy
    ## by the fraction kept. Segments entirely outside are dropped.
    p0, p1, E = clip_to_box(seg["p0"], seg["p1"], seg["E"], img_lo, img_hi)

    ## For empty images return empty arrays with the correct shapes
    if E.size == 0:
        return np.zeros((0, 3), np.int32), np.zeros(0, np.float32)

    ## Split each segment into voxels
    n_per_segment = np.ceil(np.abs(p1 - p0) / voxel_size).sum(axis=1) + 4
    nmax = int(n_per_segment.sum())

    ## np.empty doesn't initialise the values, so only the first n are valid
    idx = np.empty((nmax, 3), np.int64)
    val = np.empty(nmax, np.float64)

    n = dda(p0, p1, E, origin, voxel_size, idx, val)
    if n < 0:
        raise RuntimeError("Voxel buffer overflow in dda")

    ## Combine voxels which hit the same voxel
    ##    keys : each distinct voxel, listed once
    ##    inv  : for each dda entry, the row of keys it belongs to
    keys, inv = np.unique(idx[:n], axis=0, return_inverse=True)

    ## Sum the energies of all entries belonging to the same row of keys.
    ## ravel() is needed because some numpy versions return a 2D inv
    vals = np.bincount(inv.ravel(), weights=val[:n], minlength=len(keys))

    return keys.astype(np.int32), vals.astype(np.float32)

## Text summary of the labels, for validation plots
def format_labels(evt, labels, truth, visible):
    lines = [
        f"Event {evt}",
        f"Mode:  {Mode.name_from_index(labels['mode'])}",
        f"Enu:   {float(labels['enu']):.2f} GeV",
        f"q0:    {float(labels['q0']):.2f} GeV",
        "",
        "CC topology",
        f"  true: {CCTopology.name_from_index(labels['cctopology_truth'])}",
        f"  vis.: {CCTopology.name_from_index(labels['cctopology_visible'])}",
        "",
        f"{'Primaries':<10}{'true':>6}{'vis.':>6}{'det.':>6}",
    ]

    ## Only pi0, k0 and lambda0 have a detached count
    detached = {"npi0": "ndet_pi0", "nka0": "ndet_k0", "nlambda0": "ndet_lambda0"}
    for name in ("nproton", "nneutron", "npip", "npim", "npi0", "nkapm", "nka0", "nlambda0", "ngamma"):
        det = int(labels[detached[name]]) if name in detached else "-"
        lines.append(f"{name[1:]:<10}{int(truth[name]):>6}{int(visible[name]):>6}{det:>6}")

    lines += ["", f"{'Vertices':<10}{'att.':>6}{'det.':>6}"]
    for thr in (20, 50, 100):
        att, det = int(labels[f"nvtx_att_{thr}mev"]), int(labels[f"nvtx_det_{thr}mev"])
        lines.append(f"{f'>{thr} MeV':<10}{att:>6}{det:>6}")

    lines += ["", f"Michels: {int(labels['nmichel'])}"]
    return "\n".join(lines)

## Draw both projections with markers, and the labels in a panel on the right
## markers is a list of (label, marker style, colour, (N, 3) pixel positions)
def save_event_plot(image_xz, image_xy, lo, size, text, markers, path):
    cmap = cm.turbo.copy()
    cmap.set_under("#F0F0F0")
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), gridspec_kw={"width_ratios": [1, 1, 0.5]})

    ## The rows are always X, the columns are Z (axis 2) or Y (axis 1)
    for ax, image, col, label in ((axes[0], image_xz, 2, "Z"), (axes[1], image_xy, 1, "Y")):
        ax.imshow(image.toarray(), origin="lower", vmin=1e-6, cmap=cmap, interpolation="nearest")
        ax.add_patch(patches.Rectangle((lo[col], lo[0]), size[col], size[0], linewidth=1,
                                       edgecolor="red", facecolor="none", linestyle="dashed"))
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        for name, style, colour, pos in markers:
            if len(pos) == 0: continue
            ax.scatter(pos[:, col], pos[:, 0], marker=style, s=120, facecolor=colour,
                       edgecolor="black", linewidth=0.8, label=name)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        if ax.get_legend_handles_labels()[0]: ax.legend(loc="upper left")
        ax.set_xlabel(label)
        ax.set_ylabel("X")

    axes[2].axis("off")
    axes[2].text(0, 1, text, transform=axes[2].transAxes, va="top", family="monospace", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


## Split the deposits inside the box into tracks and showers
def find_objects(event, seg, box_lo, box_hi, min_track=10.0, min_shower=5.0, end_tol=5.0, min_gap=20.0, merge=5.0):
    trajs = event.Trajectories
    n = len(trajs)
    pdg = np.zeros(n, np.int64)
    parent = np.full(n, -1, np.int64)
    start, end = np.zeros((n, 3)), np.zeros((n, 3))
    owner = np.arange(n)               # object each trajectory belongs to
    chain = np.full(n, -1, np.int64)   # primary reached through neutrals only
    cluster = np.full(n, -1, np.int64)  # detached vertex, or -1 if attached
    seeds = defaultdict(list)           # detached vertices started by each neutral
    michel = np.zeros(n, bool)

    for i, t in enumerate(trajs):
        pdg[i], parent[i] = int(t.GetPDGCode()), int(t.GetParentId())
        points = t.Points
        for arr, point in ((start, points[0]), (end, points[len(points) - 1])):
            pos = point.GetPosition()
            arr[i] = pos.X(), pos.Y(), pos.Z()

        p = parent[i]
        if p < 0:
            chain[i] = i
            continue

        ## Don't credit a lambda or k0 with a daughter neutron's interactions
        secondary_neutron = abs(pdg[p]) == 2112 and parent[p] >= 0
        if abs(pdg[p]) in NEUTRAL_PDGS and not secondary_neutron:
            chain[i] = chain[p]

        ## Stay in the parent's vertex, unless there was a neutral gap
        cluster[i] = cluster[p]
        if abs(pdg[p]) in NEUTRAL_PDGS and np.linalg.norm(start[i] - start[p]) > min_gap:
            ## Particles produced at the same point share a vertex
            for s in seeds[p]:
                if np.linalg.norm(start[i] - start[s]) <= merge:
                    cluster[i] = s
                    break
            else:
                cluster[i] = i
                seeds[p].append(i)

        if abs(pdg[p]) in (11, 22):
            owner[i] = owner[p]        # part of the same shower
        elif abs(pdg[i]) == 11 and is_track(pdg[p]):
            if np.linalg.norm(start[i] - end[p]) > end_tol:
                owner[i] = owner[p]    # delta ray, part of the track
            else:
                ## mu -> e with matching charge. Also allow pi -> e, in case
                ## the very short muon in between wasn't saved
                michel[i] = pdg[i] * pdg[p] in (11 * 13, -11 * 211)

    mid = 0.5 * (seg["p0"] + seg["p1"])
    use = (seg["contrib"] >= 0) & np.all((mid >= box_lo) & (mid < box_hi), axis=1)
    ids, p0, p1 = seg["contrib"][use], seg["p0"][use], seg["p1"][use]
    own = owner[ids]
    edep = np.bincount(own, weights=seg["E"][use], minlength=n)

    ## Furthest deposit from each trajectory's own start point
    extent = np.zeros(n)
    for pts in (p0, p1):
        np.maximum.at(extent, ids, np.linalg.norm(pts - start[ids], axis=1))

    ## Neutrals are located by their first deposit anywhere, everything else by its start
    position = start.copy()
    valid = seg["contrib"] >= 0
    order = np.argsort(seg["t0"][valid], kind="stable")
    first_ids, first = np.unique(owner[seg["contrib"][valid]][order], return_index=True)
    neutral = np.isin(np.abs(pdg[first_ids]), list(NEUTRAL_PDGS))
    position[first_ids[neutral]] = seg["p0"][valid][order][first[neutral]]
    
    objects = []
    for i in np.flatnonzero(edep > 0):
        if np.any((position[i] < box_lo) | (position[i] > box_hi)): continue
        visible = extent[i] >= min_track if is_track(pdg[i]) else edep[i] >= min_shower

        ## A photon converting after a gap starts its own vertex. Adding n keeps its
        ## ID separate from the vertex where the photon was produced
        if np.linalg.norm(position[i] - start[i]) > min_gap:
            vertex, vertex_pos = n + i, position[i]
        elif cluster[i] >= 0:
            vertex, vertex_pos = cluster[i], start[cluster[i]]
        else:
            vertex, vertex_pos = -1, position[i]
            
        objects.append({"chain": int(chain[i]), "edep": edep[i], "position": position[i],
                        "visible": bool(visible), "michel": bool(michel[i]),
                        "cluster": int(vertex), "vertex_pos": vertex_pos})
    return objects

## Returns (visible, visible and detached) for a primary particle
def primary_visibility(particle, objects, visible_primary_ids, min_gap=20.0):
    tid, pdg = int(particle.GetTrackId()), int(particle.GetPDGCode())
    if is_track(pdg) or abs(pdg) == 11: return tid in visible_primary_ids, False
    mine = [o for o in objects if o["visible"] and o["chain"] == tid]
    visible = len(mine) >= (2 if pdg == 111 else 1)
    return visible, visible and any(np.linalg.norm(o["position"]) > min_gap for o in mine)

## List attached and detached secondary vertices, with position and energy
def find_secondary_vertices(objects, min_gap=20.0, merge=5.0):
    attached, detached = [], {}
    for o in sorted(objects, key=lambda o: -o["edep"]):
        if o["michel"]: continue

        ## Detached: sum everything connected to the same vertex
        if o["cluster"] >= 0:
            v = detached.setdefault(o["cluster"], {"position": o["vertex_pos"],
                                                   "edep": 0.0, "detached": True})
            v["edep"] += o["edep"]
            continue

        ## Attached: group by position, ignoring the primary vertex
        if np.linalg.norm(o["position"]) <= min_gap: continue
        for v in attached:
            if np.linalg.norm(o["position"] - v["position"]) <= merge:
                v["edep"] += o["edep"]
                break
        else:
            attached.append({"position": o["position"], "edep": o["edep"], "detached": False})
    return attached + list(detached.values())

## Count them above each energy threshold [MeV]
def count_secondary_vertices(vertices, thresholds=(20, 50, 100)):
    return {(name, thr): sum(v["detached"] == det and v["edep"] >= thr for v in vertices)
            for name, det in (("att", False), ("det", True)) for thr in thresholds}

def make_images(infilelist,
                output_file_name,
                image_size,
                offset,
                box_size,
                box_offset,
                exit_downstream,
                min_hits,
                threshold,
                hadron_cont):

    output_full_size = np.array([image_size, image_size, image_size])
    output_half_size = output_full_size//2
    offset = np.array(offset)
    
    ## Uniform and small pixel pitch
    ## Uses mm, the default output unit for edep-sim
    dx, dy, dz = 3.72, 3.72, 3.72
    voxel_size = np.array([dx, dy, dz])

    ## Origin for the grid, offset to avoid the vertex being at a bin edge, maybe better to jitter?
    origin = voxel_size/2

    ## Set the bounding box for defining containment
    bbox_size = output_half_size
    bbox_offset = offset
    
    ## Allow for explicit bbox setting
    if box_size is not None: bbox_size = np.array([box_size, box_size, box_size])//2
    if box_offset is not None: bbox_offset = np.array(box_offset)
    
    bbox = np.array([(-bbox_size - bbox_offset) * voxel_size + origin,
                     (bbox_size - bbox_offset) * voxel_size + origin])

    img_lo = origin + (-output_half_size - offset) * voxel_size
    img_hi = origin + ( output_half_size - offset) * voxel_size
    
    bbox_pixel = np.array([-bbox_size - bbox_offset,
                           bbox_size - bbox_offset])
    
    ## Get the file(s)
    edep_tree = ROOT.TChain("EDepSimEvents")
    groo_tree = ROOT.TChain("DetSimPassThru/gRooTracker")

    ## Allow for escaped wildcards in the input...
    files = sorted(glob(infilelist))
    if not files: raise FileNotFoundError(f"No files match {infilelist}")
    for f in files:
        edep_tree.Add(f)
        groo_tree.Add(f)

    ## Ensure ROOT doesn't manage the lifetime
    event = ROOT.TG4Event()
    edep_tree.SetBranchAddress("Event", event)

    ## lists of the objects we want to keep
    event_data_list = []

    nnc       = 0
    nmuonfail = 0
    nhadfail  = 0
    nminhits  = 0
    nselected = 0
    nempty    = 0
    
    ## Loop over events
    nevts  = edep_tree.GetEntries()
    for evt in range(nevts):

        if evt > 1000: break
        
        if evt % 100 == 0 and evt != 0:
            print(f"Processed {evt}/{nevts}")

        edep_tree.GetEntry(evt)
        groo_tree.GetEntry(evt)

        ## Add a check for empty images
        if len(event.Trajectories) <=1:
            nempty += 1
            continue

        ## Get the primary lepton (assumes a well ordered stack)
        out_lep = event.Primaries[0].Particles[0]

        ## Check this is a numuCC event
        if abs(out_lep.GetPDGCode()) != 13:
            nnc += 1
            continue

        ## Make a vectorized version of the G4 segments
        segments = extract_segments(event)

        ## Check if the muon exits
        if not exiting_muon(segments, out_lep.GetTrackId(), bbox, exit_downstream):
            nmuonfail += 1
            continue

        ## Flag up special groups
        excluded = get_excluded_masks(event)
        flag_segments(segments, excluded)
        
        ## Check if the hadrons are contained
        if hadron_cont and not hadron_contained_cut(segments, out_lep.GetTrackId(), bbox):
            nhadfail += 1
            continue
        
        ## If we pass the main selection cuts, get truth info for labels
        vertex = event.Primaries[0]
        vertex_particles = list(vertex.Particles)

        ## Skip the muon
        vertex_particles = vertex_particles[1:]

        ## Get the true particle info
        pdg_list_truth = [int(particle.GetPDGCode()) for particle in vertex_particles]
        check_unrecognized_pdgs(pdg_list_truth)
        particle_truth = get_particle_counts(pdg_list_truth)

        ## Get info for visible labels
        deposition_features = get_deposition_features(segments)

        objects = find_objects(event, segments, bbox[0], bbox[1])
        visible_pdg_list, detached_pdg_list = [], []
        for p in vertex_particles:
            visible, detached = primary_visibility(p, objects, deposition_features["visible_primary_ids"])
            if visible: visible_pdg_list.append(int(p.GetPDGCode()))
            if detached: detached_pdg_list.append(int(p.GetPDGCode()))
        
        particle_visible = get_particle_counts(visible_pdg_list)

        event_labels = get_event_features(vertex,
                                          groo_tree,
                                          particle_truth,
                                          particle_visible,
                                          deposition_features)

        ## Deal with secondary objects
        detached_counts = get_particle_counts(detached_pdg_list)
        event_labels["ndet_lambda0"] = detached_counts["nlambda0"]
        event_labels["ndet_k0"] = detached_counts["nka0"]
        event_labels["ndet_pi0"] = detached_counts["npi0"]

        vertices = [v for v in find_secondary_vertices(objects)
            if np.all((v["position"] >= bbox[0]) & (v["position"] <= bbox[1]))]
        for (name, thr), count in count_secondary_vertices(vertices).items():
            event_labels[f"nvtx_{name}_{thr}mev"] = count

        event_labels["nmichel"] = sum(o["michel"] and o["visible"] for o in objects)
        
        ## Get voxelised 3D hits, already clipped to the image volume
        coords_3d, values_3d = get_3D_image_from_event(segments, origin, voxel_size, img_lo, img_hi)

        ## Shift so that the image coordinates run from 0 to image_size - 1
        coords_3d = coords_3d + offset + output_half_size
        
        ## Sanity check as rounding at the image faces can put a tiny deposit one voxel outside
        in_image = np.all((coords_3d >= 0) & (coords_3d < output_full_size), axis=1)
        coords_3d = coords_3d[in_image]
        values_3d = values_3d[in_image]

        ## Apply threshold to 3D hits only
        if threshold > 0:
            mask = values_3d >= threshold
            values_3d = values_3d[mask]
            coords_3d = coords_3d[mask]

        ## Check we're above the minimum number of hits (in 3D)
        if np.count_nonzero(values_3d) < min_hits:
            print("Rejected event with:")
            print("--- Mode =", Mode.name_from_index(event_labels['mode']))
            print("--- True CC topology =", CCTopology.name_from_index(event_labels['cctopology_truth']))
            print("--- Vis. CC topology =", CCTopology.name_from_index(event_labels['cctopology_visible']))
            print("--- N. hits =", np.count_nonzero(values_3d))
            nminhits += 1
            continue        
        nselected += 1
        
        ## Project onto XZ (and sum duplicates)
        shape_xz = (output_full_size[0], output_full_size[2])
        row_xz = coords_3d[:, 0]
        col_xz = coords_3d[:, 2]
        this_xz = coo_matrix((values_3d, (row_xz, col_xz)), shape=shape_xz)
        this_xz .sum_duplicates()

        ## Project onto XY (and sum duplicates)
        shape_xy = (output_full_size[0], output_full_size[1])
        row_xy = coords_3d[:, 0]
        col_xy = coords_3d[:, 1]
        this_xy = coo_matrix((values_3d, (row_xy, col_xy)), shape=shape_xy)
        this_xy .sum_duplicates()        
        
        ## Keep track of events that get this far
        event_data_list.append({
            'image_xz':  this_xz,
            'image_xy':  this_xy,
            'coords_3d':  coords_3d,
            'values_3d':  values_3d,
            'event_id':   evt,
            'event_labels':  event_labels,
            'particle_truth': particle_truth,
            'particle_visible': particle_visible,
        })

        ## Optionally dump out some files to have a look at
        if make_plots:
            os.makedirs("plots", exist_ok=True)
            lo = bbox_pixel[0] + offset + output_half_size
            size = bbox_pixel[1] - bbox_pixel[0]
            text = format_labels(evt, event_labels, particle_truth, particle_visible)

            ## Convert mm to pixels (imshow puts pixel centres at whole numbers)
            def to_pixels(positions):
                pos = np.array(positions, dtype=np.float64).reshape(-1, 3)
                return (pos - origin) / voxel_size + offset + output_half_size - 0.5
            
            shown = [v for v in vertices if v["edep"] >= 20]
            markers = [
                ("Attached", "*", "white", to_pixels([v["position"] for v in shown if not v["detached"]])),
                ("Detached", "*", "magenta", to_pixels([v["position"] for v in shown if v["detached"]])),
                ("Michel", "o", "cyan", to_pixels([o["position"] for o in objects if o["michel"] and o["visible"]])),
            ]
            save_event_plot(this_xz, this_xy, lo, size, text, markers, f"plots/image_{evt}.png")
            
    ## Write the images to an hdf5 file
    with h5py.File(output_file_name, 'w', libver='latest') as fout:
        N = len(event_data_list)
        fout.attrs['N'] = N
        fout.attrs['particle_dtype'] = PARTICLE_STACK_DTYPE.descr
        fout.attrs['event_label_dtype'] = EVENT_LABEL_DTYPE.descr
        fout.attrs['Topology_enum'] = json.dumps({m.name: m.value for m in Topology})
        fout.attrs['CCTopology_enum'] = json.dumps({m.name: m.value for m in CCTopology})
        fout.attrs['Mode_enum'] = json.dumps({m.name: m.value for m in Mode})
        fout.attrs['shape_3d'] = np.array(output_full_size, dtype=np.uint16)
        fout.attrs['shape_xz'] = np.array((output_full_size[0], output_full_size[2]), dtype=np.uint16)
        fout.attrs['shape_xy'] = np.array((output_full_size[0], output_full_size[1]), dtype=np.uint16)

        ## Box used for containment and labels, in saved image pixels [lo, hi)
        fout.attrs['label_box'] = (bbox_pixel + offset + output_half_size).astype(np.int32)
        
        xyz_data, xyz_coords = [], []
        xz_data, xz_row, xz_col = [], [], []
        xy_data, xy_row, xy_col = [], [], []
        
        particle_truth_array = np.empty(N, dtype=PARTICLE_STACK_DTYPE)
        particle_visible_array = np.empty(N, dtype=PARTICLE_STACK_DTYPE)
        event_labels_array = np.empty(N, dtype=EVENT_LABEL_DTYPE)
        event_ids = np.empty(N, dtype=np.uint32)
        
        xyz_off = np.zeros(N + 1, dtype=np.int64)
        xz_off  = np.zeros(N + 1, dtype=np.int64)
        xy_off  = np.zeros(N + 1, dtype=np.int64)

        for i, ev in enumerate(event_data_list):
            xyz_data.append(ev['values_3d'].astype(np.float32))
            xyz_coords.append(ev['coords_3d'].astype(np.uint16))
            xz_data.append(ev['image_xz'].data.astype(np.float32))
            xz_row.append(ev['image_xz'].row.astype(np.uint16))
            xz_col.append(ev['image_xz'].col.astype(np.uint16))
            xy_data.append(ev['image_xy'].data.astype(np.float32))
            xy_row.append(ev['image_xy'].row.astype(np.uint16))
            xy_col.append(ev['image_xy'].col.astype(np.uint16))

            ## Event records
            particle_truth_array[i] = ev["particle_truth"]
            particle_visible_array[i] = ev["particle_visible"]
            event_labels_array[i] = ev["event_labels"]
            event_ids[i] = np.uint32(ev["event_id"])

            xyz_off[i+1] = xyz_off[i] + len(ev['values_3d'])
            xz_off[i+1]  = xz_off[i]  + len(ev['image_xz'].data)
            xy_off[i+1]  = xy_off[i]  + len(ev['image_xy'].data)

        def _cat1(chunks, dt): return np.concatenate(chunks).astype(dt) if chunks else np.zeros(0, dt)
        def _cat2(chunks, dt, c):
            ne = [x for x in chunks if x.size]
            return np.concatenate(ne).astype(dt) if ne else np.zeros((0, c), dt)

        ## Optionally include compression (none by default)
        cargs = {} #dict(compression='gzip', compression_opts=1, shuffle=True)
        fout.create_dataset('xyz_data',   data=_cat1(xyz_data, np.float32), **cargs)
        fout.create_dataset('xyz_coords', data=_cat2(xyz_coords, np.uint16, 3), **cargs)
        fout.create_dataset('xyz_offsets', data=xyz_off)
        fout.create_dataset('xz_data', data=_cat1(xz_data, np.float32), **cargs)
        fout.create_dataset('xz_row',  data=_cat1(xz_row, np.uint16), **cargs)
        fout.create_dataset('xz_col',  data=_cat1(xz_col, np.uint16), **cargs)
        fout.create_dataset('xz_offsets', data=xz_off)
        fout.create_dataset('xy_data', data=_cat1(xy_data, np.float32), **cargs)
        fout.create_dataset('xy_row',  data=_cat1(xy_row, np.uint16), **cargs)
        fout.create_dataset('xy_col',  data=_cat1(xy_col, np.uint16), **cargs)
        fout.create_dataset('xy_offsets', data=xy_off)
        fout.create_dataset("particle_truth", data=particle_truth_array)
        fout.create_dataset("particle_visible", data=particle_visible_array)
        fout.create_dataset("event_labels", data=event_labels_array)
        fout.create_dataset("event_id", data=event_ids)
        
    ## Report summary
    print(f"Selected {nselected}/{nevts} events")
    print(f"Rejected {nempty}/{nevts} as empty")   
    print(f"Rejected {nnc}/{nevts} as not numu CC")
    print(f"Rejected {nmuonfail}/{nevts} for muon kinematics")
    print(f"Rejected {nhadfail}/{nevts} for uncontained hadrons")
    print(f"Rejected {nminhits}/{nevts} which had N. hits < {min_hits}")
    ## Done
    
    
if __name__ == '__main__':

    ## Parse some args
    parser = argparse.ArgumentParser("Image maker")

    # Require an input file name and location to dump plots
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str)

    ## Image size option
    parser.add_argument('--image_size', type=int, default=512)

    ## Add vertex offset option    
    parser.add_argument('--offset', type=int, nargs=3, default=[0, 0, 0], metavar=('OX', 'OY', 'OZ'))

    ## Box size and offset for containment (otherwise image size and offset will be used)
    parser.add_argument('--box_size', type=int, default=None)
    parser.add_argument('--box_offset', type=int, nargs=3, default=None, metavar=('OX', 'OY', 'OZ'))

    ## Do we require the muon to exit downstream of the box (if it exists)
    parser.add_argument('--exit_downstream', type=int, choices=[0,1], default=1)
    
    ## Allow a minimum number of hits cut
    parser.add_argument('--min_hits', type=int, default=1)

    ## Add a threshold option
    parser.add_argument('--threshold', type=float, default=0)

    ## Add containment option
    parser.add_argument('--hadron_cont', type=int, choices=[0,1], default=1)

    # Parse arguments from command line
    args = parser.parse_args()

    ## Report arguments
    for arg in vars(args): print(arg, getattr(args, arg))

    make_images(args.input,
                args.output,
                args.image_size,
                args.offset,
                args.box_size,
                args.box_offset,
                bool(args.exit_downstream),
                args.min_hits,
                args.threshold,
                bool(args.hadron_cont))
