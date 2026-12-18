"""Settings of the paper's CIFAR-10 runs used by the reference solvers.

(C_s, C_s') per link. One-bit: C_s = 55, C_s' = 50, the setting behind the
paper's Table 5 (m = 500) row; Appendix G, Table 8 lists the same numbers for
C_s = 55, C_s' = 50. Cubic: the paper gives no CIFAR constants; C_s = 55 is
kept and C_s' = 10 accounts for the cubic link's larger backprojection gain
(E[g^4] = 3 against sqrt(2/pi) for sign); an earlier iteration chose it on
visible images. The paper uses 150 NFE for SIM-DMIS and SIM-DMFIS (100
inversion + 50 sampling steps) and 50 NFE for SIM-DMS.
"""

PAPER_CONSTANTS = {"one_bit": (55.0, 50.0), "cubic": (55.0, 10.0)}
INVERSION_STEPS = 100
SAMPLING_STEPS = 50
DMS_STEPS = 50
