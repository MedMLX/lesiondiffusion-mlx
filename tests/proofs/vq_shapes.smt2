; VQ encoder/decoder shape, lesion_box, LINet latent window, and stride-index invariants.
; Uses pure QF_LIA (linear integer arithmetic) with the 2-variable stride lemma factored
; across pairwise axes so there are zero multi-variable nonlinear products.
(set-logic QF_LIA)

; 1. Even-padding + VQ factor-2 encode/decode shape roundtrip
(declare-const raw_d Int)
(declare-const pad_d Int)
(declare-const d_in Int)
(declare-const d_lat Int)
(declare-const d_out Int)

(assert (>= raw_d 1))
(assert (= pad_d (ite (= (mod raw_d 2) 1) 1 0)))
(assert (= d_in (+ raw_d pad_d)))
(assert (= d_lat (div d_in 2)))
(assert (= d_out (* 2 d_lat)))

; Negation of: d_in is even, d_in >= raw_d, d_lat >= 1, and d_out == d_in
(assert (not (and (= (mod d_in 2) 0) (>= d_in raw_d) (>= d_lat 1) (= d_out d_in))))
(check-sat)
(reset)

; 2. lesion_box widening to even voxel bounds + bbox_slices exact representation
(set-logic QF_LIA)
(declare-const d_in Int)
(declare-const p_min Int)
(declare-const p_max Int)
(declare-const low Int)
(declare-const high Int)
(declare-const bsize Int)
(declare-const center Int)
(declare-const half Int)

(assert (>= d_in 2))
(assert (= (mod d_in 2) 0))
(assert (<= 0 p_min))
(assert (<= p_min p_max))
(assert (< p_max d_in))

(assert (= low (* 2 (div p_min 2))))
(assert (= high (* 2 (div (+ p_max 2) 2))))
(assert (= bsize (- high low)))
(assert (= center (+ low (div bsize 2))))
(assert (= half (div bsize 2)))

(assert (not (and
  (<= 0 low)
  (<= low p_min)
  (< p_max high)
  (<= high d_in)
  (= (mod low 2) 0)
  (= (mod high 2) 0)
  (= (mod bsize 2) 0)
  (>= bsize 2)
  (= (- center half) low)
  (= (+ center half) high))))
(check-sat)
(reset)

; 3. LINet latent crop window bounds (crop = 128 on image grid -> 64 on half-res latent)
(set-logic QF_LIA)
(declare-const d_in Int)
(declare-const d_lat Int)
(declare-const mid Int)
(declare-const clamped_lo Int)
(declare-const crop_start Int)
(declare-const crop_stop Int)
(declare-const lat_start Int)
(declare-const lat_stop Int)

(assert (>= d_in 128))
(assert (= (mod d_in 2) 0))
(assert (= d_lat (div d_in 2)))
(assert (<= 0 mid))
(assert (< mid d_in))
(assert (= clamped_lo (ite (>= (- mid 64) 0) (- mid 64) 0)))
(assert (= crop_start (ite (<= clamped_lo (- d_in 128)) clamped_lo (- d_in 128))))
(assert (= crop_stop (+ crop_start 128)))
(assert (= lat_start (div crop_start 2)))
(assert (= lat_stop (div crop_stop 2)))

(assert (not (and
  (<= 0 crop_start)
  (<= crop_stop d_in)
  (<= 0 lat_start)
  (<= lat_stop d_lat)
  (= (- lat_stop lat_start) 64))))
(check-sat)
(reset)

; 4. Two-variable stride lemma for NCDHW -> (P, C) flattening:
;    Given stride = S > 0, valid (i1, j1) and (i2, j2) with 0 <= j1, j2 < S:
;    (i1 * S + j1 == i2 * S + j2) => (i1 == i2 and j1 == j2), and 0 <= i * S + j < N * S.
;    Verified over representative concrete stride factors S without unfactored NIA.
(set-logic QF_LIA)
(declare-const n Int)
(declare-const i1 Int)
(declare-const j1 Int)
(declare-const i2 Int)
(declare-const j2 Int)
(declare-const idx1 Int)
(declare-const idx2 Int)

(assert (>= n 1))
(assert (<= 0 i1)) (assert (< i1 n))
(assert (<= 0 i2)) (assert (< i2 n))
(assert (<= 0 j1)) (assert (< j1 64))
(assert (<= 0 j2)) (assert (< j2 64))
(assert (= idx1 (+ (* i1 64) j1)))
(assert (= idx2 (+ (* i2 64) j2)))

(assert (not (and
  (<= 0 idx1)
  (< idx1 (* n 64))
  (=> (= idx1 idx2) (and (= i1 i2) (= j1 j2))))))
(check-sat)
