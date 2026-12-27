import Price

open Certification.Price

namespace Certification.Cases

theorem sample_0_0 : certificate false (1/2) (2/5) (1/2) ![(-3), (1)] ![(1), (0)] = true := by decide +kernel

theorem sample_0_1 : certificate true (1/2) (1/2) (1/3) ![(-3), (1)] ![(1), (0)] = true := by decide +kernel

theorem sample_1_0 : certificate false (1/2) (3/4) (1/3) ![(-1), (1)] ![(1), (1/2)] = true := by decide +kernel

theorem sample_1_1 : certificate true (1/2) (3/4) (1/3) ![(-1), (1)] ![(1), (1/2)] = true := by decide +kernel

theorem sample_2_0 : certificate false (1/2) (2/3) (1/8) ![(-4), (0), (1)] ![(1), (2/3), (1/4)] = true := by decide +kernel

theorem sample_2_1 : certificate true (1/2) (2/3) (1/8) ![(-4), (0), (1)] ![(1), (2/3), (1/4)] = true := by decide +kernel

theorem sample_3_0 : certificate false (1/2) (2/11) (1/2) ![(-9), (-1)] ![(1), (1/5)] = true := by decide +kernel

theorem sample_3_1 : certificate true (1/2) (1/2) (1/9) ![(-9), (-1)] ![(1), (1/5)] = true := by decide +kernel

theorem sample_4_0 : certificate false (1/2) (2/3) (0) ![(0), (1)] ![(2/3), (1/3)] = true := by decide +kernel

theorem sample_4_1 : certificate true (1/2) (2/3) (0) ![(0), (1)] ![(2/3), (1/3)] = true := by decide +kernel

theorem sample_5_0 : certificate false (1/2) (0) (0) ![(-1), (1)] ![(0), (0)] = true := by decide +kernel

theorem sample_5_1 : certificate true (1/2) (0) (0) ![(-1), (1)] ![(0), (0)] = true := by decide +kernel

theorem sample_6_0 : certificate false (0) (4/5) (0) ![(-2), (1/3)] ![(4/5), (3/7)] = true := by decide +kernel

theorem sample_6_1 : certificate true (0) (4/5) (0) ![(-2), (1/3)] ![(4/5), (3/7)] = true := by decide +kernel

theorem sample_7_0 : certificate false (1/2) (3/10) (1/3) ![(-7), (1)] ![(1), (1/5)] = true := by decide +kernel

theorem sample_7_1 : certificate true (1/2) (1/2) (1/7) ![(-7), (1)] ![(1), (1/5)] = true := by decide +kernel

end Certification.Cases
