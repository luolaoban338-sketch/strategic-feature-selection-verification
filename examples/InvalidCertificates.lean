import Cases
open Certification.Price
example : certificate false (1/2) (2/5 + 1) (1/2) ![(-3), (1)] ![(1), (0)] = false := by decide +kernel
example : certificate false (1/2) (2/5) (-1) ![(-3), (1)] ![(1), (0)] = false := by decide +kernel
example : certificate true (1/2) (1/2 + 1) (1/3) ![(-3), (1)] ![(1), (0)] = false := by decide +kernel
example : certificate true (1/2) (1/2) (-1) ![(-3), (1)] ![(1), (0)] = false := by decide +kernel
example : certificate false (1/2) (3/4 + 1) (1/3) ![(-1), (1)] ![(1), (1/2)] = false := by decide +kernel
example : certificate false (1/2) (3/4) (-1) ![(-1), (1)] ![(1), (1/2)] = false := by decide +kernel
example : certificate true (1/2) (3/4 + 1) (1/3) ![(-1), (1)] ![(1), (1/2)] = false := by decide +kernel
example : certificate true (1/2) (3/4) (-1) ![(-1), (1)] ![(1), (1/2)] = false := by decide +kernel
example : certificate false (1/2) (2/3 + 1) (1/8) ![(-4), (0), (1)] ![(1), (2/3), (1/4)] = false := by decide +kernel
example : certificate false (1/2) (2/3) (-1) ![(-4), (0), (1)] ![(1), (2/3), (1/4)] = false := by decide +kernel
example : certificate true (1/2) (2/3 + 1) (1/8) ![(-4), (0), (1)] ![(1), (2/3), (1/4)] = false := by decide +kernel
example : certificate true (1/2) (2/3) (-1) ![(-4), (0), (1)] ![(1), (2/3), (1/4)] = false := by decide +kernel
example : certificate false (1/2) (2/11 + 1) (1/2) ![(-9), (-1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate false (1/2) (2/11) (-1) ![(-9), (-1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate true (1/2) (1/2 + 1) (1/9) ![(-9), (-1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate true (1/2) (1/2) (-1) ![(-9), (-1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate false (1/2) (2/3 + 1) (0) ![(0), (1)] ![(2/3), (1/3)] = false := by decide +kernel
example : certificate false (1/2) (2/3) (-1) ![(0), (1)] ![(2/3), (1/3)] = false := by decide +kernel
example : certificate true (1/2) (2/3 + 1) (0) ![(0), (1)] ![(2/3), (1/3)] = false := by decide +kernel
example : certificate true (1/2) (2/3) (-1) ![(0), (1)] ![(2/3), (1/3)] = false := by decide +kernel
example : certificate false (1/2) (0 + 1) (0) ![(-1), (1)] ![(0), (0)] = false := by decide +kernel
example : certificate false (1/2) (0) (-1) ![(-1), (1)] ![(0), (0)] = false := by decide +kernel
example : certificate true (1/2) (0 + 1) (0) ![(-1), (1)] ![(0), (0)] = false := by decide +kernel
example : certificate true (1/2) (0) (-1) ![(-1), (1)] ![(0), (0)] = false := by decide +kernel
example : certificate false (0) (4/5 + 1) (0) ![(-2), (1/3)] ![(4/5), (3/7)] = false := by decide +kernel
example : certificate false (0) (4/5) (-1) ![(-2), (1/3)] ![(4/5), (3/7)] = false := by decide +kernel
example : certificate true (0) (4/5 + 1) (0) ![(-2), (1/3)] ![(4/5), (3/7)] = false := by decide +kernel
example : certificate true (0) (4/5) (-1) ![(-2), (1/3)] ![(4/5), (3/7)] = false := by decide +kernel
example : certificate false (1/2) (3/10 + 1) (1/3) ![(-7), (1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate false (1/2) (3/10) (-1) ![(-7), (1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate true (1/2) (1/2 + 1) (1/7) ![(-7), (1)] ![(1), (1/5)] = false := by decide +kernel
example : certificate true (1/2) (1/2) (-1) ![(-7), (1)] ![(1), (1/5)] = false := by decide +kernel
