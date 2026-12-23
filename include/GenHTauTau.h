#pragma once

#include <algorithm>
#include <array>
#include <cstdlib>
#include <vector>

#include "FLAF/include/GenLepton.h"

namespace hh_bbww {
    // Gen H->tautau, legs ordered by the pt of the full tau. Without exactly two taus from one Higgs
    // the candidate is empty: zero p4s, and -1 for the kind and the hadron counts.
    struct GenHTauTau {
        LorentzVectorM cand_p4{0, 0, 0, 0};
        std::array<LorentzVectorM, 2> leg_p4{};      // last-copy tau
        std::array<LorentzVectorM, 2> leg_vis_p4{};  // its visible decay products
        std::array<int, 2> leg_kind{-1, -1};         // GenLepton::Kind
        std::array<int, 2> leg_nChargedHadrons{-1, -1};
        std::array<int, 2> leg_nNeutralHadrons{-1, -1};
    };

    inline GenHTauTau GetGenHTauTau(const std::vector<reco_tau::gen_truth::GenLepton>& leptons) {
        constexpr int tau_pdg = 15, higgs_pdg = 25;
        std::vector<const reco_tau::gen_truth::GenLepton*> legs;
        std::vector<const reco_tau::gen_truth::GenParticle*> higgs;
        for (const auto& lepton : leptons) {
            if (std::abs(static_cast<int>(lepton.firstCopy().pdgId)) != tau_pdg)
                continue;
            for (const auto* mother : lepton.mothers()) {
                if (static_cast<int>(mother->pdgId) == higgs_pdg) {
                    legs.push_back(&lepton);
                    higgs.push_back(mother);
                }
            }
        }

        GenHTauTau cand;
        if (legs.size() != 2 || higgs[0]->p4 != higgs[1]->p4)
            return cand;
        // The mother and not the sum of the taus, which misses the photons they radiate.
        cand.cand_p4 = higgs[0]->p4;
        if (legs[0]->lastCopy().p4.pt() < legs[1]->lastCopy().p4.pt())
            std::swap(legs[0], legs[1]);
        for (size_t leg_id = 0; leg_id < legs.size(); ++leg_id) {
            const auto& leg = *legs[leg_id];
            cand.leg_p4[leg_id] = leg.lastCopy().p4;
            cand.leg_vis_p4[leg_id] = LorentzVectorM(leg.visibleP4());
            cand.leg_kind[leg_id] = static_cast<int>(leg.kind());
            cand.leg_nChargedHadrons[leg_id] = static_cast<int>(leg.nChargedHadrons());
            cand.leg_nNeutralHadrons[leg_id] = static_cast<int>(leg.nNeutralHadrons());
        }
        return cand;
    }
}  // namespace hh_bbww
