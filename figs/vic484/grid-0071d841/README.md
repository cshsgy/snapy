# My grid of one-step tracer runs (not jihenghu's scan) at #488 head 0071d841 and at the check-only head 22cce3a9

`scan_tracers.py` on the test_tracer_shortfall.py setup: pulses 5..400 Pa x steps 300..5215 s x four patterns x FP32/FP64 = 360 runs per device. `scan_{cuda,cpu}_r5.txt`: at 0071d841 (342 accepted, 18 rejected, lowest accepted end ratio +3.00947e-4 CUDA / +3.00948e-4 CPU). `scan_{cuda,cpu}_22cce3a9.txt`: the same grid at the check-only head (same counts and lowest value). The script records accept/reject and the lowest ratio only, not the rejection cause.
