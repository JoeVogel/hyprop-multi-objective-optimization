"""Shared fitness evaluation for one propeller candidate."""

import logging
import math


logger = logging.getLogger(__name__)


def safe_real(x):
    """Check if value is a valid real number. If not return 0.0"""
    if isinstance(x, complex):
        return 0.0
    if x is None or not math.isfinite(float(x)):
        return 0.0
    return float(x)


class CandidateEvaluator:
    def __init__(self, aerial_evaluation_method, aquatic_evaluation_method, max_blade_number):
        self.aerial_evaluation_method = aerial_evaluation_method
        self.aquatic_evaluation_method = aquatic_evaluation_method
        self.max_blade_number = max_blade_number

    def _cavitation_penalty(
            self,
            cav: float,
            gamma: float = 1.0,
    ) -> float:
        """
        Calculates a penalty based on the cavitating proportion.

        param cav: Cavitating proportion (0 to 1)
        param gamma: Exponent to control penalty growth
            1 = linear,
            >1 = convex, more severe in higher cavitation,
            <1 = concave, more severe in lower cavitation)
        """
        cav = max(0.0, min(1.0, cav))  # Clamp to [0, 1]
        penalty = cav ** gamma
        return penalty

    def _solidity_penalty(
            self,
            rotor,
            min_r_frac: float = 0.20,   # minimum radial fraction to start checking (e.g., 0.10)
            sigma_root: float = 0.24,   # sigma_max at x = min_r_frac (e.g., 0.20)
            sigma_tip: float  = 0.14,   # sigma_max at x = 1.0
            # Normalization / saturation controls
            tau_mean: float = 0.10,     # mean relative violation that maps to penalty=1 (before mixing)
            tau_max: float  = 0.20,     # max relative violation that maps to penalty=1 (before mixing)
            beta: float = 0.70,         # mix weight: mean vs max (0..1)
            weight_power: float = 2.0,  # w_i = x^weight_power (emphasize tip)
            eps: float = 1e-12
    ) -> float:
        secs = getattr(rotor, "sections", None)
        if not secs:
            return 0.0

        R = float(getattr(rotor, "blade_radius", 0.0))
        if R <= 0.0:
            return 0.0

        B = int(getattr(rotor, "n_blades", 0))
        if B <= 0:
            return 0.0

        l_denom = max(eps, (1.0 - min_r_frac))
        slope = (sigma_tip - sigma_root) / l_denom

        h_denom = (1.0 / min_r_frac) - 1.0

        def sigma_max(x: float) -> float:
            # clamp x to [min_r_frac, 1.0]
            x = max(min_r_frac, min(1.0, x))

            # Linear interpolation between (min_r_frac, sigma_root) and (1.0, sigma_tip)
            # return max(eps, sigma_root + slope * (x - min_r_frac)) # linear

            # Hyperbolic interpolation
            num = (1.0 / x) - 1.0
            return sigma_tip + (sigma_root - sigma_tip) * (num / h_denom)  # adjusted hyperbolic

        violations = []
        weights = []

        for sec in secs:
            r  = float(getattr(sec, "radius", 0.0))
            if r <= 0.0:
                continue

            x = r / R
            if x < min_r_frac or x > 1.0:
                continue

            sigma_i = float(getattr(sec, "sigma"))
            sigma_i_max = sigma_max(x)

            # Relative violation (0 if within limit, >0 if violated)
            rel_violation = max(0.0, (sigma_i - sigma_i_max) / sigma_i_max)

            # Weight to emphasize tip (0 if within limit, >0 if violated)
            weight = x ** weight_power

            violations.append(rel_violation)
            weights.append(weight)

        if not violations:
            return 0.0

        # Weighted mean violation
        weighted_sum = sum(weights) + eps
        mean_violation = sum(v * w for v, w in zip(violations, weights)) / weighted_sum

        # Weighted max violation
        max_violation = max(violations)

        # Map to penalty [0,1]
        mean_penalty = min(1.0, mean_violation / max(eps, tau_mean))
        max_penalty  = min(1.0, max_violation  / max(eps, tau_max))

        # Combined penalty
        penalty = beta * mean_penalty + (1.0 - beta) * max_penalty
        return max(0.0, min(1.0, penalty))

    def _blade_count_penalty(
            self,
            B: int,
            B_max: int,
            gamma: float = 2.0
        ) -> float:
        """
        Calculates a penalty based on the number of blades.
        """
        if B == 2:
            return 0.0

        denominator = max(1, (B_max - 2))
        penalty = ((B - 2) / denominator) ** gamma

        return max(0.0, min(1.0, penalty))

    def _compute_aerial_fitness(self, raw_result, solidity_penalty, blade_count_penalty):
        """
        Computes aerial fitness based on efficiency and penalties.
        """
        solidity_alpha = 0.7  # weight of solidity penalty
        blade_count_alpha = 0.7  # weight of blade count penalty

        fitness = raw_result * (1.0 - solidity_alpha * solidity_penalty) * (1.0 - blade_count_alpha * blade_count_penalty)
        return fitness

    def _compute_aquatic_fitness(self, raw_result, cavitation_penalty, solidity_penalty):
        """
        Computes aquatic fitness based on efficiency, cavitation penalty, and torque penalty.
        """
        cavitation_alpha = 1.0  # weight of cavitation penalty
        solidity_alpha = 0.2  # weight of solidity penalty, low in aquatic to prioritize cavitation

        fitness = raw_result * (1.0 - cavitation_alpha * cavitation_penalty) * (1.0 - solidity_alpha * solidity_penalty)
        return fitness

    def evaluate_air(self, rotor):
        """
        Aerial evaluation for a given rotor.
        """
        try:
            aT, aQ, aP, aJ, aCT, aCQ, aCP, aEta, FM = self.aerial_evaluation_method.evaluate(rotor)

            solidity_penalty = self._solidity_penalty(rotor, sigma_root=0.40, sigma_tip=0.12)
            blade_count_penalty = self._blade_count_penalty(rotor.n_blades, self.max_blade_number)

            if (aJ == 0):
                # Use Figure of Merit in hover
                a_fitness = FM
            else:
                # Use efficiency otherwise
                a_fitness = aEta

            fitness = self._compute_aerial_fitness(a_fitness, solidity_penalty, blade_count_penalty)
            fitness = safe_real(fitness)

            return fitness, {"T": aT, "Q": aQ, "P": aP, "J": aJ, "CT": aCT, "CQ": aCQ, "CP": aCP, "eta": aEta, "FM": FM, "solidity_penalty": solidity_penalty, "blade_count_penalty": blade_count_penalty}
        except Exception as e:
            logger.warning(f"Aerial evaluation failed: {e}")
            fitness = 0.0  # penalization
            return fitness, None

    def evaluate_water(self, rotor):
        """
        Aquatic evaluation for a given rotor.
        """

        try:
            wT, wQ, wP, wJ, wCT, wCQ, wCP, wEta, cavitating_proportion, QI = self.aquatic_evaluation_method.evaluate(rotor)

            cavitation_penalty  = self._cavitation_penalty(cavitating_proportion)
            solidity_penalty = self._solidity_penalty(rotor, sigma_root=0.70, sigma_tip=0.25)

            if (wJ == 0):
                # Use Quality Index as fitness in bollard pull
                w_fitness = QI
            else:
                # Use efficiency otherwise
                w_fitness = wEta

            fitness = self._compute_aquatic_fitness(w_fitness, cavitation_penalty, solidity_penalty)
            fitness = safe_real(fitness)

            return fitness, {"T": wT, "Q": wQ, "P": wP, "J": wJ, "CT": wCT, "CQ": wCQ, "CP": wCP, "eta": wEta, "cavitating_proportion": cavitating_proportion, "QI": QI, "cavitation_penalty": cavitation_penalty, "solidity_penalty": solidity_penalty}
        except Exception as e:
            logger.warning(f"Aquatic evaluation failed: {e}")
            fitness = 0.0  # penalization
            return fitness, None
