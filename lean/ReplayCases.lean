import Risk

/- Generated with replay_cases.py. Every literal is an exact ratio.
   Each proof compares a Python result with a separate arithmetic test. -/
namespace Certification.ReplayCases

def checkPass (w before after high : ℚ) (approved : Bool) : Prop :=
  before ≤ after ∧ after ≤ w ∧ w ≤ high ∧
  (approved = true ↔ 20 ≤ after) ∧ (approved = true ↔ 20 ≤ w)

def twoClosed (x y : ℚ) : ℕ × List ℕ :=
  if 40 ≤ x+y ∧ (20 ≤ x ∨ 20 ≤ y) then
    (1,(if 20 ≤ x then [0] else []) ++ (if 20 ≤ y then [1] else []))
  else (2,[])

def transfer (z : ℚ) : ℕ × List ℕ :=
  (2, if 1/z ≤ 1/80 + 1/40 then [0,1] else [0])

def powerCheck (a c d U r : ℚ) (n m : ℕ) : Prop :=
  min 1 (a * (1+c*d/U)^(n-m)) ≤ r ∧ r ≤ 1

theorem ons_above :
    checkPass (1 - (1/4)*(-5348024557502465/70368744177664))
      (2814749767106559/140737488355328) (5629499534213121/281474976710656)
      (1407374883553281/70368744177664) true := by
  norm_num [checkPass]

theorem eb_above :
    checkPass (1 - (1/2)*(-5348024557502465/140737488355328))
      (2814749767106559/140737488355328) (5629499534213121/281474976710656)
      (1407374883553281/70368744177664) true := by
  norm_num [checkPass]

theorem static_above :
    checkPass (1 - (19/20)*(-5629499534213121/281474976710656))
      (2814749767106559/140737488355328) (20)
      (1407374883553281/70368744177664) true := by
  norm_num [checkPass]

theorem historical_above :
    checkPass (2^4 * (1 - (-4503599627370497/9007199254740992)/2))
      (5629499534213113/281474976710656) (20)
      (1407374883553283/70368744177664) true := by
  norm_num [checkPass]

theorem joint_above :
    twoClosed (1 - (-7318349394477057/140737488355328)/2) (1 + 24/2) = (1, [0]) := by
  norm_num [twoClosed]

theorem ons_tie :
    checkPass (1 - (1/4)*(-76))
      (5629499534213117/281474976710656) (20)
      (5629499534213123/281474976710656) true := by
  norm_num [checkPass]

theorem eb_tie :
    checkPass (1 - (1/2)*(-38))
      (5629499534213117/281474976710656) (20)
      (5629499534213123/281474976710656) true := by
  norm_num [checkPass]

theorem static_tie :
    checkPass (1 - (19/20)*(-20))
      (5629499534213117/281474976710656) (20)
      (5629499534213123/281474976710656) true := by
  norm_num [checkPass]

theorem historical_tie :
    checkPass (2^4 * (1 - (-1/2)/2))
      (5629499534213113/281474976710656) (20)
      (1407374883553283/70368744177664) true := by
  norm_num [checkPass]

theorem joint_tie :
    twoClosed (1 - (-52)/2) (1 + 24/2) = (1, [0]) := by
  norm_num [twoClosed]

theorem ons_below :
    checkPass (1 - (1/4)*(-5348024557502463/70368744177664))
      (1407374883553279/70368744177664) (5629499534213119/281474976710656)
      (2814749767106561/140737488355328) false := by
  norm_num [checkPass]

theorem eb_below :
    checkPass (1 - (1/2)*(-5348024557502463/140737488355328))
      (1407374883553279/70368744177664) (5629499534213119/281474976710656)
      (2814749767106561/140737488355328) false := by
  norm_num [checkPass]

theorem static_below :
    checkPass (1 - (19/20)*(-5629499534213119/281474976710656))
      (1407374883553279/70368744177664) (5629499534213119/281474976710656)
      (2814749767106561/140737488355328) false := by
  norm_num [checkPass]

theorem historical_below :
    checkPass (2^4 * (1 - (-9007199254740991/18014398509481984)/2))
      (5629499534213113/281474976710656) (5629499534213119/281474976710656)
      (1407374883553283/70368744177664) false := by
  norm_num [checkPass]

theorem joint_below :
    twoClosed (1 - (-7318349394477055/140737488355328)/2) (1 + 24/2) = (2, []) := by
  norm_num [twoClosed]

theorem fallback_pass :
    transfer ((1-(-1/4503599627370496)/2)*(1-(-3612262201120085/70368744177664)/2)) = (2, [0, 1]) := by
  norm_num [transfer]

theorem fallback_hold :
    transfer ((1-(0)/2)*(1-(-3612262201120085/70368744177664)/2)) = (2, [0]) := by
  norm_num [transfer]

theorem underflow_2 :
    checkPass ((1/20)^250 * (1 - 19/20*(-999999999999999980003468347394201181668805192897008518188648311830772414627428725464789434929992439754776075181077037056))^2)
      (0) (0)
      (1219103139207351/273406340597876490546562778389702670669146178861651554553221325801244124899921990402939147127881728) false := by
  norm_num [checkPass]

theorem underflow_3 :
    checkPass ((1/20)^250 * (1 - 19/20*(-999999999999999980003468347394201181668805192897008518188648311830772414627428725464789434929992439754776075181077037056))^3)
      (0) (47388384095514226106143225403146240)
      (4235995331031394875631544081603100672) true := by
  norm_num [checkPass]

theorem cancelled_residual :
    let x : ℚ := 2^60-2^60-100
    let z := ((x+1)^2 - (101/100)*x^2)/101
    (-6666219250414745/2251799813685248) ≤ z ∧ z ≤ (-833277406301843/281474976710656) := by
  norm_num

theorem power_first :
    powerCheck (1/20) (1/2) (1/3) 2
      (1206016287796005304753630635856096913862498377054085025430856858992827/10000000000000000000000000000000000000000000000000000000000000000000000) 11 0 := by
  norm_num [powerCheck, min_def]

theorem power_pilot :
    powerCheck (1/20) (1/2) (1/3) 2
      (4041221419806670096021947873799725651577503429355281207133058984910859/50000000000000000000000000000000000000000000000000000000000000000000000) 11 5 := by
  norm_num [powerCheck, min_def]

theorem power_no_bets :
    powerCheck (1/20) (1/2) (1/3) 2
      (1/20) 9 9 := by
  norm_num [powerCheck, min_def]

theorem power_saturated :
    powerCheck (1/20) (1/2) (1/3) 2
      (1) 50 0 := by
  norm_num [powerCheck, min_def]

theorem power_tiny :
    powerCheck (1/20) (1/2) (1/1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000) 2
      (1000000000000000000000000000000000000000000000000000000000000000000007/20000000000000000000000000000000000000000000000000000000000000000000000) 5 1 := by
  norm_num [powerCheck, min_def]

theorem power_zero :
    powerCheck (1/20) (1/2) (0) 2
      (1/20) 11 1 := by
  norm_num [powerCheck, min_def]

theorem coverage :
    ((29/200) : ℚ) = 1/10 + (1-1/10)*(1/20) := by
  norm_num

end Certification.ReplayCases
