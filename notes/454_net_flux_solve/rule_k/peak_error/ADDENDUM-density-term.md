# Addendum, written AFTER the results of the planned runs and before the runs below

Seen: with both limiters undone the runs of D are valid and the error does not fall (12.7 and 12.2 K); the ladder drops it to 3.4 and 3.2 K at half the step; in the first solve of G0 the explicit part alone leaves 348 K exact and the net-flux solve makes 8.6 K, with no cut and no reversed face.

**H6 (added).** In `two.py` the solve's mass flux at a face is A + h rho_f du* + A d(rho_donor)/rho_donor: the last term (S0) makes the mass flux follow the donor layer's end-of-solve density. Face composition and heat per mass stay at their start-of-solve values. When a contact crosses most of a layer in a step, the donor density changes a lot, the volume carried no longer matches, and pressure work changes T.
Switch **N**: S0 = 0, nothing else. A diagnostic, not a proposed rule: its stability and accuracy elsewhere are not tested.
Same measure, validity and criterion as the plan (less than half of the peak error left in BOTH cases, valid run). Also: N with E, O, EO; N on P and B; N at half and a third of the step; N with donor-cell reconstruction; N at 20 m/s; solve-by-solve record. Also the reference with snapy's limiter off: same bits mean it never cuts or floors anything there. Same peak within 8 layers of the contact for the ladder, because the small-step peaks sit at the window's edge.
