"""Extra per-jet and per-event branches for jet-origin / score-response studies.

add_jet_study(pruned_ev, leptons, isRealData) adds fields to pruned_ev.SelJet
(one jet per event or a list of jets) and flat per-event fields to pruned_ev.
Missing values are -99. MC-truth fields are only added for MC.
"""

import numpy as np
import awkward as ak

from BTVNanoCommissioning.utils.selection import fineflav

CONE = 0.4
MISSING = -99
NHAD = 3  # stored weakly decaying b/c hadrons per jet, by pT

_EV_F = [
    "nPVgood",
    "rho",
    "metPt",
    "metPhi",
    "metNanoPt",
    "metNanoPhi",
    "ht",
    "llPt",
    "mtW",
]
_EV_F += [
    f"lep{i}{v}"
    for i in (1, 2)
    for v in ("Pt", "Eta", "Phi", "PdgId", "Dxy", "Dz", "Iso")
]
# LHE: everything the V+jets stitching / NLO reweighting can use, plus lepton flavour
_LHE = ["Njets", "Nb", "Nc", "Nuds", "Nglu", "NpNLO", "NpLO", "HT", "HTIncoming", "Vpt"]
_EV_MC = (
    ["nTrueInt", "nPU"]
    + [f"lhe{v}" for v in _LHE]
    + ["lheLepFlav"]
    + [
        "genTopPt",
        "genAntitopPt",
    ]
)
_EV_INT = ["nPVgood", "nPU", "lheLepFlav"] + [f"lhe{v}" for v in _LHE if v[0] == "N"]
_JET_RECO = [
    "nanoIdx",
    "sortIdx",
    "chEmEF",
    "chHEF",
    "neEmEF",
    "neHEF",
    "muEF",
    "nConstituents",
    "chMultiplicity",
    "neMultiplicity",
    "nMuons",
    "nElectrons",
    "area",
    "rawFactor",
    "UParTAK4RegPtRawCorr",
    "UParTAK4RegPtRawCorrNeutrino",
    "UParTAK4V1RegPtRawCorr",
    "UParTAK4V1RegPtRawCorrNeutrino",
    "btagDeepFlavB",
    "btagUParTAK4B",
    "btagUParTAK4CvB",
    "btagUParTAK4CvL",
    "btagUParTAK4CvNotB",
    "btagUParTAK4QvG",
    "btagUParTAK4SvCB",
    "btagUParTAK4SvUDG",
    "btagUParTAK4UDG",
    "btagUParTAK4TauVJet",
    "btagPNetTauVJet",
    "genJetIdx",
    "nBHadrons",
    "nCHadrons",
    "muonIdx1",
    "muonIdx2",
    "muonSubtrFactor",
    "muonSubtrDeltaEta",
    "muonSubtrDeltaPhi",
    "PNetRegPtRawCorr",
    "PNetRegPtRawCorrNeutrino",
    "hfEmEF",
]
_SV = ["dR", "pt", "mass", "ntracks", "dlenSig", "dxySig", "charge"]
_NJ = ["dR", "pt", "eta", "nanoIdx"]
_NJ_SC = [
    "btagNoPIDParTAK4HFvLF",
    "btagNoPIDParTAK4BvC",
    "btagUParTAK4HFvLF",
    "btagUParTAK4BvC",
]
_NJ_MC = ["hadronFlavour", "partonFlavour", "fineFlav"]
_LEP = ["dR", "pt", "ptrel", "iso", "idx"]
_PARTS = [f"parTScore_{s}" for s in ("heavy", "light", "prompt", "fake", "tau")]
_LEP_COMMON = ["charge", "sip3d", "dxy", "dz", "jetIdx", "jetPtRelv2"] + _PARTS
_MU_X = _LEP_COMMON + ["looseId", "mediumId", "tightId", "softMvaId"]
_EL_X = _LEP_COMMON + ["mvaNoIso_WP90", "mvaIso_WP90"]
_GEN = ["pt", "eta", "phi", "mass", "hadronFlavour", "partonFlavour", "nB", "nC", "dR"]
_HAD = ["pt", "eta", "phi", "pdgId", "dR", "fromB", "semilep"]
_HAD += ["q0", "q0HP", "qorig", "qorig2"]
_HP = ["pdgId", "pt", "dR", "mother"]
_TAU = ["pt", "dR", "decay", "visPt", "visEta", "visPhi"]

# branch names for array_writer's schema (data trees simply lack the MC ones)
JET_BRANCHES = (
    _JET_RECO
    + [f"sv_{v}" for v in _SV]
    + [f"nj_{v}" for v in _NJ + _NJ_SC + _NJ_MC]
    + [f"nl_{v}" for v in ("dR", "pt", "pdgId")]
    + [f"nmu_{v}" for v in _LEP + _MU_X + ["genPartFlav"]]
    + [f"nel_{v}" for v in _LEP + _EL_X + ["genPartFlav"]]
    + [f"gen_{v}" for v in _GEN]
    + ["nBhad", "nChad", "nChadFromB"]
    + [f"had{i}_{v}" for i in range(1, NHAD + 1) for v in _HAD]
    + [f"hp_{v}" for v in _HP]
    + [f"tau_{v}" for v in _TAU]
)
EVENT_BRANCHES = ["run", "luminosityBlock", "event"] + _EV_F + _EV_MC


def _dr(a, b):
    dphi = (a.phi - b.phi + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt((a.eta - b.eta) ** 2 + dphi**2)


def _ptrel(j, m):
    """momentum of m transverse to the jet axis j"""
    jp = (j.pt * np.cos(j.phi), j.pt * np.sin(j.phi), j.pt * np.sinh(j.eta))
    mp = (m.pt * np.cos(m.phi), m.pt * np.sin(m.phi), m.pt * np.sinh(m.eta))
    cx = jp[1] * mp[2] - jp[2] * mp[1]
    cy = jp[2] * mp[0] - jp[0] * mp[2]
    cz = jp[0] * mp[1] - jp[1] * mp[0]
    return np.sqrt(cx**2 + cy**2 + cz**2) / np.sqrt(
        jp[0] ** 2 + jp[1] ** 2 + jp[2] ** 2
    )


def _fill(x, dtype=np.float32):
    return ak.values_astype(ak.fill_none(x, MISSING), dtype)


def _nearest(jets, objs, self_veto=False):
    """nearest obj per jet: (record or None, dR or None)"""
    p = ak.cartesian({"j": jets, "o": objs}, axis=1, nested=True)
    dr = _dr(p.j, p.o)
    if self_veto:
        dr = ak.where(dr < 1e-3, 999.0, dr)
    best = ak.argmin(dr, axis=-1, keepdims=True)
    return ak.firsts(p.o[best], axis=-1), ak.firsts(dr[best], axis=-1), p, dr


def _kin(c, **extra):
    d = {"pt": c.pt, "eta": c.eta, "phi": c.phi}
    d.update(extra)
    return ak.zip(d)


def _heavy_hadrons(gp):
    """weakly decaying b and c hadrons per event, with decay-chain flags"""
    n = ak.to_numpy(ak.num(gp.pdgId))
    off = np.repeat(np.cumsum(n) - n, n)
    pdg = ak.to_numpy(ak.flatten(gp.pdgId)).astype(np.int64)
    mo = ak.to_numpy(ak.flatten(gp.genPartIdxMother)).astype(np.int64)
    mo = np.where(mo >= 0, mo + off, -1)
    a = np.abs(pdg)
    had = (a > 100) & (a < 10000) & ((a // 10) % 10 != 0)
    isb = had & (((a // 100) % 10 == 5) | ((a // 1000) % 10 == 5))
    isc = had & ~isb & (((a // 100) % 10 == 4) | ((a // 1000) % 10 == 4))

    def has_daughter(mask):
        out = np.zeros(len(a), bool)
        out[mo[mask & (mo >= 0)]] = True
        return out

    weak = (isb & ~has_daughter(isb)) | (isc & ~has_daughter(isc))
    # ancestor walks (the pruned GenPart chain is short; 60 steps is ample)
    fromb = np.zeros(len(a), bool)
    cur = mo.copy()
    for _ in range(60):
        v = cur >= 0
        if not v.any():
            break
        fromb[v] |= isb[cur[v]]
        cur[v] = mo[cur[v]]
    semi = np.zeros(len(a), bool)
    lep = np.flatnonzero((a == 11) | (a == 13))
    cur = mo[lep]
    for _ in range(60):
        cur = cur[cur >= 0]
        if not len(cur):
            break
        semi[cur] = True
        cur = mo[cur]
    # Walk up the hadron chain, copies of one particle collapsed:
    # q0 = |pdgId| of the first parton (quark or gluon) above the hadrons,
    # q0HP = that parton has the fromHardProcess flag,
    # qorig = its ancestor (6 = top, 24 = W, 21 = gluon, ...), qorig2 = the next one.
    # 0 = not in the stored chain.
    sf = ak.to_numpy(ak.flatten(gp.statusFlags)).astype(np.int64)
    h = np.flatnonzero(weak)
    cur = mo[h]
    res = np.zeros((4, len(h)), np.int64)  # q0, q0HP, qorig, qorig2
    stage = np.zeros(len(h), np.int64)
    for _ in range(80):
        live = (cur >= 0) & (stage < 3)
        if not live.any():
            break
        c0 = np.where(live, cur, 0)
        ac = np.where(live, a[c0], 0)
        s0 = live & (stage == 0) & ((ac <= 5) | (ac == 21))
        res[0, s0], res[1, s0] = ac[s0], (sf[c0[s0]] >> 8) & 1
        s1 = live & (stage == 1) & (ac != res[0])
        res[2, s1] = ac[s1]
        s2 = live & (stage == 2) & (ac != res[2])
        res[3, s2] = ac[s2]
        stage += s0 | s1 | s2
        cur = np.where(live, mo[c0], -1)
    chain = {}
    for i, k in enumerate(("q0", "q0HP", "qorig", "qorig2")):
        chain[k] = np.zeros(len(a), np.int64)
        chain[k][h] = res[i]

    def unflat(x):
        return ak.unflatten(x, n)

    rec = ak.zip(
        {
            "pt": gp.pt,
            "eta": gp.eta,
            "phi": gp.phi,
            "pdgId": gp.pdgId,
            "isb": unflat(isb),
            "fromB": unflat(fromb),
            "semilep": unflat(semi),
            **{k: unflat(v) for k, v in chain.items()},
        }
    )
    return rec[unflat(weak)]


def _nom_lep(ev, lep):
    """The nominal lepton behind a (possibly scale-shifted) selected lepton."""
    for f, c in (("nomMuIdx", "MuonNom"), ("nomElIdx", "ElectronNom")):
        if f in lep.fields:
            return ak.firsts(ev[c][ak.singletons(lep[f])])
    return lep


def add_jet_study(
    proc,
    shift,
    pruned_ev,
    leptons,
    isRealData,
    coll="SelJet",
    muons=None,
    electrons=None,
    met=None,
    deferred=False,
):
    """proc, shift: the processor and its systematic shift name (array_writer
    writes shifted trees only for --array-systs shifts/both: skip the work otherwise);
    leptons: list of one-lepton-per-event records aligned with pruned_ev;
    muons/electrons: full collections, if the workflow replaced pruned_ev.Muon/Electron
    met: the corrected MET of this shift, if the workflow replaced pruned_ev.MET
    """
    if shift != "nominal" and getattr(proc, "arraySysts", "none") not in (
        "shifts",
        "both",
        "union",
    ):
        return pruned_ev
    if (
        shift != "nominal"
        and getattr(proc, "_union", None) is not None
        and not deferred
    ):
        # union: array_writer runs this later, on the events with new rows only
        proc._js_args = dict(
            leptons=leptons,
            isRealData=isRealData,
            coll=coll,
            muons=muons,
            electrons=electrons,
            met=met,
        )
        return pruned_ev
    jets = pruned_ev[coll]
    flat = jets.ndim == 1
    if flat:
        jets = ak.unflatten(jets, np.ones(len(jets), dtype=np.int64))
    # --array-systs union: every pass fills its rows from the nominal objects
    # (array_writer.start_union), so a row is the same whichever shift selected it
    nom = "JetNom" in pruned_ev.fields
    if nom:
        jets = pruned_ev.JetNom[jets.sortIdx]
        met = pruned_ev.METNom
        muons, electrons = pruned_ev.MuonNom, pruned_ev.ElectronNom
        leptons = [_nom_lep(pruned_ev, l) for l in leptons]
    jk = _kin(jets)
    out = {"sortIdx": jets.sortIdx} if nom else {}

    # JES/JER-varied jet pT, from the nominal corrected jets (MC only;
    # same jets, so events crossing a selection cut are not covered)
    for f in jets.fields:
        if f.startswith(("JES_", "JER_")):
            n = f.replace("_", "", 1)
            out[f"pt_{n}Up"], out[f"pt_{n}Down"] = jets[f].up.pt, jets[f].down.pt

    # --- reco environment (data and MC) ---
    sv = pruned_ev.SV
    s, d, _, _ = _nearest(jk, _kin(sv, **{v: sv[v] for v in _SV[1:] if v != "pt"}))
    out["sv_dR"] = d
    for v in _SV[1:]:
        out[f"sv_{v}"] = s[v]

    aj = pruned_ev.JetNom if nom else pruned_ev.Jet
    njf = {v: aj[v] for v in _NJ_SC + ["nanoIdx"]}
    if not isRealData:
        njf.update({v: aj[v] for v in _NJ_MC if v != "fineFlav"})
        njf["fineFlav"] = fineflav(aj)
    o, d, _, _ = _nearest(jk, _kin(aj, **njf), self_veto=True)
    out["nj_dR"] = d
    for v in ["pt", "eta"] + list(njf):
        out[f"nj_{v}"] = o[v]

    if leptons:
        lk = ak.concatenate([_kin(l, pdgId=l.pdgId)[:, None] for l in leptons], axis=1)
        o, d, _, _ = _nearest(jk, lk)
        out["nl_dR"], out["nl_pt"], out["nl_pdgId"] = d, o.pt, o.pdgId

    for tag, col, iso in (
        ("nmu", pruned_ev.Muon if muons is None else muons, "pfRelIso04_all"),
        (
            "nel",
            pruned_ev.Electron if electrons is None else electrons,
            "pfRelIso03_all",
        ),
    ):
        f = {"iso": col[iso], "idx": ak.local_index(col.pt)}
        extra = _MU_X if tag == "nmu" else _EL_X
        f.update({v: col[v] for v in extra if v in col.fields})
        if not isRealData:
            f["genPartFlav"] = col.genPartFlav
        o, d, _, _ = _nearest(jk, _kin(col, **f))
        out[f"{tag}_dR"], out[f"{tag}_pt"] = d, o.pt
        out[f"{tag}_ptrel"] = _ptrel(jk, o)
        for v in f:
            out[f"{tag}_{v}"] = o[v]

    # --- MC truth ---
    if not isRealData:
        gj = ak.pad_none(pruned_ev.GenJet, 1, axis=1)
        gi = jets.genJetIdx
        ok = (gi >= 0) & (gi < ak.num(pruned_ev.GenJet))
        g = gj[ak.where(ok, gi, 0)]
        g = ak.mask(g, ok)
        for v in ("pt", "eta", "phi", "mass", "hadronFlavour", "partonFlavour"):
            out[f"gen_{v}"] = g[v]
        out["gen_nB"], out["gen_nC"] = g.nBHadrons, g.nCHadrons
        out["gen_dR"] = _dr(jk, g)

        hh = _heavy_hadrons(pruned_ev.GenPart)
        p = ak.cartesian({"j": jk, "h": hh}, axis=1, nested=True)
        dr = _dr(p.j, p.h)
        inc = dr < CONE
        h, hdr = p.h[inc], dr[inc]
        out["nBhad"] = ak.sum(h.isb, axis=-1)
        out["nChad"] = ak.sum(~h.isb, axis=-1)
        out["nChadFromB"] = ak.sum(~h.isb & h.fromB, axis=-1)
        order = ak.argsort(h.pt, axis=-1, ascending=False)
        h = ak.pad_none(h[order], NHAD, axis=-1)
        hdr = ak.pad_none(hdr[order], NHAD, axis=-1)
        for i in range(NHAD):
            for v in _HAD:
                out[f"had{i + 1}_{v}"] = hdr[..., i] if v == "dR" else h[v][..., i]

        gp = pruned_ev.GenPart
        a = abs(gp.pdgId)
        hard = (((gp.statusFlags >> 7) & 1) == 1) & ((a <= 5) | (a == 21)) & (gp.pt > 1)
        mom = ak.where(gp.genPartIdxMother >= 0, gp.genPartIdxMother, 0)
        hp = gp[hard]
        hpk = _kin(
            hp,
            pdgId=hp.pdgId,
            mother=ak.where(hp.genPartIdxMother >= 0, gp.pdgId[mom][hard], 0),
        )
        o, d, _, _ = _nearest(jk, hpk)
        o = ak.mask(o, d < CONE)
        out["hp_dR"] = ak.mask(d, d < CONE)
        for v in ("pdgId", "pt", "mother"):
            out[f"hp_{v}"] = o[v]

        # gen tau: last copy before the decay (full momentum, neutrino included);
        # vis* = sum of its direct daughters without neutrinos;
        # decay = 11 / 13 for tau -> e / mu, 0 for hadronic
        last = ((gp.statusFlags >> 13) & 1) == 1
        tau = (a == 15) & last
        tl = ak.local_index(gp.pt)
        dau = ak.zip(
            {
                "mo": gp.genPartIdxMother,
                "a": a,
                "px": gp.pt * np.cos(gp.phi),
                "py": gp.pt * np.sin(gp.phi),
                "pz": gp.pt * np.sinh(gp.eta),
            }
        )
        tp = ak.cartesian({"t": tl[tau], "d": dau}, axis=1, nested=True)
        isd = tp.t == tp.d.mo
        vis = isd & (tp.d.a != 12) & (tp.d.a != 14) & (tp.d.a != 16)
        px = ak.sum(ak.where(vis, tp.d.px, 0), axis=-1)
        py = ak.sum(ak.where(vis, tp.d.py, 0), axis=-1)
        pz = ak.sum(ak.where(vis, tp.d.pz, 0), axis=-1)
        vpt = np.sqrt(px**2 + py**2)
        lepd = ak.max(
            ak.where(isd & ((tp.d.a == 11) | (tp.d.a == 13)), tp.d.a, 0), axis=-1
        )
        tk = _kin(
            gp[tau],
            decay=ak.fill_none(lepd, 0),
            visPt=vpt,
            visEta=np.arcsinh(pz / np.maximum(vpt, 1e-6)),
            visPhi=np.arctan2(py, px),
        )
        o, d, _, _ = _nearest(jk, tk)
        o = ak.mask(o, d < CONE)
        out["tau_dR"] = ak.mask(d, d < CONE)
        for v in _TAU[2:] + ["pt"]:
            out[f"tau_{v}"] = o[v]

    ints = (
        "Idx",
        "idx",
        "pdgId",
        "ntracks",
        "charge",
        "Flav",
        "Flavour",
        "nB",
        "nC",
        "fromB",
        "semilep",
        "q0",
        "q0HP",
        "qorig",
        "qorig2",
        "decay",
        "mother",
        "fineFlav",
        "Id",
        "WP90",
    )
    new = {}
    for k, x in out.items():
        isint = k.endswith(ints) or k in ("nBhad", "nChad", "nChadFromB")
        x = _fill(x, np.int32 if isint else np.float32)
        new[k] = ak.firsts(x) if flat else x
    if nom:  # nominal kinematics, not cast: as in the trees without union
        for k in ("pt", "mass"):
            new[k] = ak.firsts(jets[k]) if flat else jets[k]
    # one record rebuild instead of one per field (each costs ~8 ms)
    sel = pruned_ev[coll]
    pruned_ev[coll] = ak.zip(
        {**{f: sel[f] for f in sel.fields}, **new},
        depth_limit=sel.ndim,
        with_name=sel.layout.purelist_parameter("__record__"),
        behavior=sel.behavior,
    )

    # --- per event ---
    met = pruned_ev.MET if met is None else met
    ev = {
        "nPVgood": pruned_ev.PV.npvsGood,
        "rho": pruned_ev.Rho.fixedGridRhoFastjetAll,
        # PuppiMET with the JEC of this shift propagated (common_shifts "MET")
        "metPt": met.pt,
        "metPhi": met.phi,
        "metNanoPt": pruned_ev.PuppiMET.pt,
        "metNanoPhi": pruned_ev.PuppiMET.phi,
        "ht": ak.sum(aj.pt[(aj.pt > 20) & (abs(aj.eta) < 2.5)], axis=1),
    }
    for f in met.fields:
        if f.startswith(("JES_", "JER_", "MET_UnclusteredEnergy")):
            n = "UES" if f.startswith("MET_") else f.replace("_", "", 1)
            ev[f"metPt_{n}Up"] = met[f].up.pt
            ev[f"metPt_{n}Down"] = met[f].down.pt
    if leptons:
        l1 = leptons[0]
        for i, lp in enumerate(leptons[:2]):
            for f in sorted(
                {
                    f
                    for l in leptons
                    for f in l.fields
                    if f.startswith(("pt_Muon", "pt_Electron"))
                }
            ):
                ev[f"lep{i + 1}Pt_{f[3:]}"] = lp[f] if f in lp.fields else lp.pt
        for i, lp in enumerate(leptons[:2]):
            # muons: pfRelIso04_all, electrons: pfRelIso03_all (as the control plots)
            iso = "pfRelIso03_all"
            if "pfRelIso04_all" in lp.fields:
                lp = ak.with_field(
                    lp,
                    ak.where(abs(lp.pdgId) == 13, lp.pfRelIso04_all, lp.pfRelIso03_all),
                    "isoSel",
                )
                iso = "isoSel"
            for v, x in (
                ("Pt", "pt"),
                ("Eta", "eta"),
                ("Phi", "phi"),
                ("PdgId", "pdgId"),
                ("Dxy", "dxy"),
                ("Dz", "dz"),
                ("Iso", iso),
            ):
                ev[f"lep{i + 1}{v}"] = lp[x]
        ev["mtW"] = np.sqrt(
            2 * l1.pt * ev["metPt"] * (1 - np.cos(l1.phi - ev["metPhi"]))
        )
        if len(leptons) > 1:
            l2 = leptons[1]
            px = l1.pt * np.cos(l1.phi) + l2.pt * np.cos(l2.phi)
            py = l1.pt * np.sin(l1.phi) + l2.pt * np.sin(l2.phi)
            ev["llPt"] = np.sqrt(px**2 + py**2)
    if not isRealData:
        ev["nTrueInt"] = pruned_ev.Pileup.nTrueInt
        ev["nPU"] = pruned_ev.Pileup.nPU
        if "LHE" in pruned_ev.fields:
            for v in _LHE:
                if v in pruned_ev.LHE.fields:
                    ev[f"lhe{v}"] = pruned_ev.LHE[v]
        if "LHEPart" in pruned_ev.fields:
            # same lepton-flavour input as the V+jets stitching (correction.py)
            pid = abs(pruned_ev.LHEPart.pdgId)
            ev["lheLepFlav"] = ak.max(
                ak.where((pid == 11) | (pid == 13) | (pid == 15), pid, 0), axis=1
            )
        if "GenPart" in pruned_ev.fields:
            gp = pruned_ev.GenPart
            last = gp.hasFlags(["isLastCopy"])
            ev["genTopPt"] = ak.firsts(gp[(gp.pdgId == 6) & last].pt)
            ev["genAntitopPt"] = ak.firsts(gp[(gp.pdgId == -6) & last].pt)
    for k, x in ev.items():
        isint = k in _EV_INT or k.endswith("PdgId")
        pruned_ev[k] = _fill(x, np.int32 if isint else np.float32)
    return pruned_ev


def attach_lepton_shifts(shifts):
    """Copy the lepton scale/resolution-shifted pT onto the nominal leptons
    (fields pt_<shift name>), so the nominal tree can carry them."""
    nom = shifts[0][0]
    for c, name in shifts[1:]:
        for coll in ("Muon", "Electron"):
            if name and name.startswith(coll) and coll in c and coll in nom:
                nom[coll] = ak.with_field(nom[coll], c[coll].pt, f"pt_{name}")
    return shifts
