; SlabVqAutoencoder halo, downsample, upsample, and group-partition invariants (QF_LIA).
(set-logic QF_LIA)

; 1. Slab halo & crop partition invariant:
;    For depth D >= 1, step >= 1, slab [start, stop) with stop = min(start + step, D),
;    halo [lo, hi) with lo = max(0, start - 1), hi = min(D, stop + 1):
;    0 <= lo <= start < stop <= hi <= D, and relative slice [start - lo, stop - lo)
;    has exact length (stop - start) inside [0, hi - lo).
(declare-const depth Int)
(declare-const step Int)
(declare-const start Int)
(declare-const stop Int)
(declare-const lo Int)
(declare-const hi Int)
(declare-const rel_start Int)
(declare-const rel_stop Int)

(assert (>= depth 1))
(assert (>= step 1))
(assert (<= 0 start))
(assert (< start depth))
(assert (= stop (ite (<= (+ start step) depth) (+ start step) depth)))
(assert (= lo (ite (>= (- start 1) 0) (- start 1) 0)))
(assert (= hi (ite (<= (+ stop 1) depth) (+ stop 1) depth)))
(assert (= rel_start (- start lo)))
(assert (= rel_stop (- stop lo)))

(assert (not (and
  (<= 0 lo)
  (<= lo start)
  (< start stop)
  (<= stop hi)
  (<= hi depth)
  (<= 0 rel_start)
  (< rel_start rel_stop)
  (<= rel_stop (- hi lo))
  (= (- rel_stop rel_start) (- stop start)))))
(check-sat)
(reset)

; 2. Slab downsample invariant:
;    For D_in = 2 * d_out, slab [start, stop) on d_out with 0 <= start < stop <= d_out,
;    read [2*start, end) where end = min(D_in, 2*stop + 1), pad_end = 2*stop + 1 - end:
;    pad_end >= 0, padded length == 2*(stop - start) + 1, and stride-2 valid conv
;    output count == (2*(stop - start) + 1 - 3)/2 + 1 == stop - start.
(set-logic QF_LIA)
(declare-const d_out Int)
(declare-const d_in Int)
(declare-const start Int)
(declare-const stop Int)
(declare-const r_start Int)
(declare-const r_end Int)
(declare-const pad_end Int)
(declare-const tile_len Int)

(assert (>= d_out 1))
(assert (= d_in (* 2 d_out)))
(assert (<= 0 start))
(assert (< start d_out))
(assert (< start stop))
(assert (<= stop d_out))
(assert (= r_start (* 2 start)))
(assert (= r_end (ite (<= (+ (* 2 stop) 1) d_in) (+ (* 2 stop) 1) d_in)))
(assert (= pad_end (- (+ (* 2 stop) 1) r_end)))
(assert (= tile_len (+ (- r_end r_start) pad_end)))

(assert (not (and
  (<= 0 r_start)
  (< r_start r_end)
  (<= r_end d_in)
  (>= pad_end 0)
  (<= pad_end 1)
  (= tile_len (+ (* 2 (- stop start)) 1))
  (= (+ (div (- tile_len 3) 2) 1) (- stop start)))))
(check-sat)
(reset)

; 3. Slab upsample invariant:
;    For 0 <= start < stop <= d_in, halo [lo, hi) with lo = max(0, start - 1), hi = min(d_in, stop + 1):
;    output slice [2*(start - lo), 2*(stop - lo)) has length 2*(stop - start) inside [0, 2*(hi - lo)).
(set-logic QF_LIA)
(declare-const d_in Int)
(declare-const start Int)
(declare-const stop Int)
(declare-const lo Int)
(declare-const hi Int)
(declare-const out_lo Int)
(declare-const out_hi Int)

(assert (>= d_in 1))
(assert (<= 0 start))
(assert (< start stop))
(assert (<= stop d_in))
(assert (= lo (ite (>= (- start 1) 0) (- start 1) 0)))
(assert (= hi (ite (<= (+ stop 1) d_in) (+ stop 1) d_in)))
(assert (= out_lo (* 2 (- start lo))))
(assert (= out_hi (* 2 (- stop lo))))

(assert (not (and
  (<= 0 out_lo)
  (< out_lo out_hi)
  (<= out_hi (* 2 (- hi lo)))
  (= (- out_hi out_lo) (* 2 (- stop start))))))
(check-sat)
(reset)

; 4. VQ channel group partition (_VQ_CHANNELS = 96, _VQ_GROUPS = 16, width = 6)
(set-logic QF_LIA)
(declare-const g Int)
(declare-const c_start Int)
(declare-const c_stop Int)

(assert (<= 0 g))
(assert (< g 16))
(assert (= c_start (* g 6)))
(assert (= c_stop (+ c_start 6)))

(assert (not (and
  (<= 0 c_start)
  (< c_start c_stop)
  (<= c_stop 96))))
(check-sat)
