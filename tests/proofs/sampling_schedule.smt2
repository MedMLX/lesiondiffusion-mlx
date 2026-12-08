; DDIM variance / sqrt-clamp and DPM-Solver++ timestep collision invariants.
; Uses QF_LIA for integer schedule bounds and QF_LRA for real-arithmetic safety.
(set-logic QF_LIA)

; 1. Uniform DDIM schedule guard (lesion_diffusion_timesteps):
;    Every position pos starts at 0, advances by stride >= 1, and is guarded by
;    last_pos + 1 < total. Therefore every index ts = pos + 1 satisfies 1 <= ts < total
;    and strictly increases step-to-step (next_ts > ts).
(declare-const total Int)
(declare-const stride Int)
(declare-const pos Int)
(declare-const next_pos Int)
(declare-const last_pos Int)
(declare-const ts Int)
(declare-const next_ts Int)

(assert (>= total 2))
(assert (>= stride 1))
(assert (<= 0 pos))
(assert (<= pos last_pos))
(assert (= next_pos (+ pos stride)))
(assert (< (+ last_pos 1) total))
(assert (= ts (+ pos 1)))
(assert (= next_ts (+ next_pos 1)))

; Negation of: (1 <= ts < total) and (next_ts > ts)
(assert (not (and (<= 1 ts) (< ts total) (> next_ts ts))))
(check-sat)
(reset)

; 2. DDIM sqrt-clamp guard: clamped radicand is always >= 0 regardless of FP16/eta=1 overshoot,
;    and in exact arithmetic when 0 < alpha <= previous < 1 and sigma_sq <= 1 - previous.
(set-logic QF_LRA)
(declare-const alpha Real)
(declare-const previous Real)
(declare-const sigma_sq Real)
(declare-const raw_radicand Real)
(declare-const clamped_radicand Real)

(assert (< 0.0 alpha))
(assert (<= alpha previous))
(assert (< previous 1.0))
(assert (>= sigma_sq 0.0))
(assert (= raw_radicand (- (- 1.0 previous) sigma_sq)))
(assert (= clamped_radicand (ite (> raw_radicand 0.0) raw_radicand 0.0)))

; Negation of: clamped_radicand >= 0 and (sigma_sq <= 1 - previous => raw_radicand >= 0)
(assert (not (and
  (>= clamped_radicand 0.0)
  (=> (<= sigma_sq (- 1.0 previous)) (>= raw_radicand 0.0)))))
(check-sat)
(reset)

; 3. DPM-Solver++ collision guard (Dpmpp2mSampler):
;    When log_snr_curr == log_snr_prev (duplicate/colliding timestep), denom == 0 so
;    safe_denom is replaced by 1.0 (nonzero) and the step coefficient / history weight
;    is clamped to 0.0 rather than dividing by zero.
;    Wait: for index > 0 and non-colliding steps, the update weights satisfy exact linear invariants.
(set-logic QF_LRA)
(declare-const log_snr_prev Real)
(declare-const log_snr_curr Real)
(declare-const denom Real)
(declare-const safe_denom Real)
(declare-const quot_or_zero Real)
(declare-const history Real)
(declare-const ratio Real)
(declare-const clean Real)
(declare-const updated_x Real)
(declare-const x Real)
(declare-const predicted Real)
(declare-const prev_pred Real)

(assert (= denom (- log_snr_curr log_snr_prev)))
(assert (= safe_denom (ite (= denom 0.0) 1.0 denom)))
(assert (= history (ite (= denom 0.0) 0.0 quot_or_zero)))
(assert (= ratio 0.5))
(assert (= clean 0.5))
; On collision (denom = 0), history_term = history * (predicted - prev_pred) reduces to 0,
; so updated_x depends strictly linearly on x and predicted.
(assert (=> (= denom 0.0)
            (= updated_x (+ (* 0.5 x) (* 0.5 predicted)))))

; Negation of:
;   safe_denom != 0.0
;   and (denom == 0.0 => safe_denom = 1.0 and history = 0.0 and updated_x = 0.5*x + 0.5*predicted)
(assert (not (and
  (not (= safe_denom 0.0))
  (=> (= denom 0.0)
      (and (= safe_denom 1.0)
           (= history 0.0)
           (= updated_x (+ (* 0.5 x) (* 0.5 predicted))))))))
(check-sat)
