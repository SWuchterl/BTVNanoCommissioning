import awkward as ak
import hist
import numpy as np
from coffea import processor

from BTVNanoCommissioning.helpers.func import update
from BTVNanoCommissioning.helpers.update_branch import missing_branch
from BTVNanoCommissioning.utils.AK4_parameters import correction_config
from BTVNanoCommissioning.utils.correction import (
    common_shifts,
    jetveto,
    load_lumi,
    load_SF,
)
from BTVNanoCommissioning.utils.selection import MET_filters, jet_id

# Inclusive jets in ZeroBias data (2024 vs 2025 at the same number of good PVs), JEC as obj_eff.
# Per jet: pT, |eta|, Tight ID, in veto map, npv, event activity (pT sum of the OTHER jets with
# pT > 15 GeV), charged / neutral multiplicity. Events: npv. No event-level jet veto.
W = hist.storage.Weight()
A_NPV = hist.axis.Variable([0, 20, 30, 40, 50, 60, 100], name="npv")
A_PT = hist.axis.Variable([15, 20, 25, 30, 40, 50, 70, 100, 200], name="pt")
A_AE = hist.axis.Variable([0, 1.3, 2.5, 3.0, 4.7], name="abseta")


class NanoProcessor(processor.ProcessorABC):
    def __init__(
        self,
        year="2024",
        campaign="Summer24",
        name="",
        isSyst=False,
        isArray=False,
        noHist=False,
        chunksize=75000,
        ttbar_reweights="none",
    ):
        self._year = year
        self._campaign = campaign
        self.lumiMask = load_lumi(campaign)
        selmod = (
            "ObjEffM" if "ObjEffM" in correction_config.get(campaign, {}) else "WcM_2D"
        )
        self.SF_map = load_SF(year, campaign, selmod)

    def process(self, events):
        events = missing_branch(events, f"{self._year}_{self._campaign}")
        events = events[
            self.lumiMask(events.run, events.luminosityBlock)
            & (events.HLT.ZeroBias if "ZeroBias" in events.HLT.fields else False)
        ]
        events = events[MET_filters(events, self._campaign)]
        out = {
            "evt": hist.Hist(A_NPV, storage=W),
            "jet": hist.Hist(
                A_NPV,
                A_PT,
                A_AE,
                hist.axis.Boolean(name="jetid"),
                hist.axis.Boolean(name="inmap"),
                hist.axis.Variable([0, 15, 40, 80, 160, 1e5], name="ht"),
                hist.axis.Variable([0, 3, 5, 7, 10, 100], name="nch"),
                hist.axis.Variable([0, 2, 4, 6, 9, 100], name="nneu"),
                storage=W,
            ),
            "jet_raw": hist.Hist(
                A_NPV,
                hist.axis.Variable(
                    [8, 10, 12, 15, 20, 25, 30, 40, 50, 70], name="ptraw"
                ),
                A_AE,
                storage=W,
            ),
            # environment: pT sum of the other jets with pT > 30 GeV; nearest other jet (pT > 15 GeV)
            "jet_env": hist.Hist(
                A_NPV,
                A_PT,
                A_AE,
                hist.axis.Variable([0, 30, 60, 120, 250, 1e5], name="ht30"),
                hist.axis.Variable([0.4, 0.6, 0.8, 1.2, 2.0, 10], name="drnn"),
                hist.axis.Variable([15, 20, 30, 50, 1e5], name="ptnn"),
                storage=W,
            ),
            "frac": hist.Hist(
                hist.axis.StrCategory(["neHEF", "neEmEF", "chHEF"], name="var"),
                hist.axis.Variable([0, 30, 45, 100], name="npv"),
                hist.axis.Variable([15, 20, 30, 50, 100], name="pt"),
                hist.axis.Variable([0, 1.3, 2.5], name="abseta"),
                hist.axis.Regular(25, 0, 1, name="value"),
                storage=W,
            ),
        }
        if len(events) == 0:  # empty files miss branches (e.g. Rho)
            return {events.metadata["dataset"]: out}
        noveto = type("C", (), {})()
        noveto.SF_map = {k: v for k, v in self.SF_map.items() if k != "jetveto"}
        noveto._year, noveto._campaign, noveto.isSyst = (
            self._year,
            self._campaign,
            False,
        )
        _, shifts = common_shifts(noveto, events)
        ev = update(events, shifts[0][0])
        npv = ev.PV.npvsGood
        out["evt"].fill(npv=npv)
        jets = ev.Jet[(ev.Jet.pt > 15) & (abs(ev.Jet.eta) < 4.7)]
        jid = ak.fill_none(
            jet_id(
                type("E", (), {"Jet": jets})(), self._campaign, max_eta=5.2, min_pt=0
            ),
            False,
        )
        inmap = jetveto(jets, self.SF_map) > 0
        n = ak.num(jets)
        fj = ak.flatten(jets)
        ht = np.repeat(
            ak.to_numpy(ak.sum(jets.pt, axis=1)), ak.to_numpy(n)
        ) - ak.to_numpy(fj.pt)
        fnpv = np.repeat(ak.to_numpy(npv), ak.to_numpy(n))
        out["jet"].fill(
            npv=fnpv,
            pt=fj.pt,
            abseta=abs(fj.eta),
            jetid=ak.flatten(jid),
            inmap=ak.flatten(inmap),
            ht=ht,
            nch=fj.chMultiplicity,
            nneu=fj.nConstituents - fj.chMultiplicity,
        )
        good = ak.flatten(jid & ~inmap)
        pt30 = ak.where(jets.pt > 30, jets.pt, 0)
        ht30 = np.repeat(
            ak.to_numpy(ak.sum(pt30, axis=1)), ak.to_numpy(n)
        ) - ak.to_numpy(ak.flatten(pt30))
        ja, jb = ak.unzip(ak.cartesian([jets, jets], nested=True))
        dr = ja.delta_r(jb)
        dr = ak.where(
            dr > 0, dr, 99
        )  # ponytail: self = dr 0 (two jets at exactly dr 0 do not exist)
        inn = ak.argmin(dr, axis=2, keepdims=True)
        drnn = ak.flatten(ak.fill_none(ak.flatten(dr[inn], axis=2), 9.9))
        ptnn = ak.flatten(ak.fill_none(ak.flatten(jb.pt[inn], axis=2), 1e4))
        drnn = np.minimum(ak.to_numpy(drnn), 9.9)
        out["jet_env"].fill(
            npv=fnpv[good],
            pt=fj.pt[good],
            abseta=abs(fj.eta[good]),
            ht30=ht30[good],
            drnn=drnn[good],
            ptnn=ak.to_numpy(ptnn)[good],
        )
        for v in ["neHEF", "neEmEF", "chHEF"]:
            out["frac"].fill(
                var=v,
                npv=fnpv[good],
                pt=fj.pt[good],
                abseta=abs(fj.eta[good]),
                value=fj[v][good],
            )
        rj = ev.Jet[abs(ev.Jet.eta) < 4.7]
        frj = ak.flatten(rj)
        out["jet_raw"].fill(
            npv=np.repeat(ak.to_numpy(npv), ak.to_numpy(ak.num(rj))),
            ptraw=frj.pt_raw,
            abseta=abs(frj.eta),
        )
        return {events.metadata["dataset"]: out}

    def postprocess(self, accumulator):
        return accumulator
