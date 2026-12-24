# gate 6 read, 138 values, 2026-12-24 16:19Z
## hashes
776fdad01e40c96489f39ff74f8e17a5bc2311e63172918bcfc63e6227b84730  gh/MANIFEST.md
2e7c06eca049382fcf95cab2d4dc0b252ab1cedc9db32c939d0fdd46b9193ad4  gh/canoe147-old-value-check-record.md
2f36e3eb58c535d47e313573f030ce9276d1a38405687c9d660dd76ee4e4daa9  gh/old-values_2026-12-22_original-grid.json
00e6a4cb754285afe0bafc31501dba5a1f5166edf835f412f26c026efae5a4d5  gh/old-values_substitute-grid_1-thread_regenerated.json
038272eeca2aa5a2a33daf7b950b524651ba8d1b4992894595daa283e2f81c71  gh/old-values_substitute-grid_4-threads.json
ccf5c05cb49b948fb2f76f18dcce49c3075f055afc482b54f43e1b3591608e66  gh/queue-environment-check.md
a8bbaf251c83991515c3b14052221e7d287433248c2706979b981f8a4a0f4cf1  gh2/SOURCE-MANIFEST.md
87f1ed0552ae7586a644c94c2e171caa65ed89dcde88d920cee5879b8f804a8e  gh2/colweight_ps.json
e53a9336a6a79b95aff802cdc6a4a977368024444ca730a7ca8b8fb850a21043  gh2/gate6_scores.json
dd6d0918f5d43d0c4feeb8dec5f2a17071f907b8b03e8c7234f90917afebe6ef  gh2/options_eval.json
283273f823c888ca010cd109e1c34f2d500e3e9f2168f47e3e2785da5cd951e3  gh2/tables.md
b70ee885ecc841506c83bf443f1542950651becc41b61e29da346e5b59a3d1e7  gh3/ADDENDUM_RULED.md
928a329a58328a238484925c3288cc0b2b34e7c4935e4dc0f6a465f8f4bdd89f  gh3/RULES-MANIFEST.md
dc1ca59dfc8b2e935e696903024c4db0f118a971d1162064c34bf14d2b8f922b  gh3/RULES.md
## compare490
numeric leaves: 22Dec 410 | 1-thread 410 | 4-thread 410
1-thread: compared 410 | equal 410 | different 0 | 22Dec keys missing in it 0 | extra keys ignored 0
4-thread: compared 410 | equal 399 | different 11 | 22Dec keys missing in it 0 | extra keys ignored 0
   gap_p64_stock_024h/ps_cw/C96/rms | 168.80734639125592 | 168.8073463912559 | abs 2.8e-14 | rel 1.7e-16
   gap_p64_stock_024h/ps_cell/C96/rms | 169.99744608584015 | 169.99744608584018 | abs 2.8e-14 | rel 1.7e-16
   gap_p64_stock_024h/ps_cw/C96/mean | -9.103587341481977e-09 | -9.103585468488664e-09 | abs 1.9e-15 | rel 2.1e-07
   gap_p64_stock_024h/u850/order_C48_C96/rms | -0.01353063537805817 | -0.013530635378057848 | abs 3.2e-16 | rel 2.4e-14
   gap_p64_stock_024h/v850/order_C48_C96/rms | 0.002486673604785535 | 0.0024866736047858547 | abs 3.2e-16 | rel 1.3e-13
   gap_p64_stock_024h/u850/C96/rms | 0.9918159290513584 | 0.9918159290513582 | abs 2.2e-16 | rel 2.2e-16
   gap_p64_stock_024h/v850/C96/rms | 1.0169592473007742 | 1.016959247300774 | abs 2.2e-16 | rel 2.2e-16
   gap_p64_stock_024h/ps_cell/order_C48_C96/rms | -0.02178165086888978 | -0.021781650868889942 | abs 1.6e-16 | rel 7.5e-15
   gap_p64_stock_024h/T850/C96/rms | 0.44256464610320195 | 0.4425646461032019 | abs 5.6e-17 | rel 1.3e-16
   gap_p64_stock_024h/v850/C96/mean | -4.528709337626077e-05 | -4.528709337625266e-05 | abs 8.1e-18 | rel 1.8e-13
   gap_p64_stock_024h/T850/C96/mean | 0.037027046044782394 | 0.0370270460447824 | abs 6.9e-18 | rel 1.9e-16
   max abs 2.8e-14 | max rel 2.1e-07 | all C96-related: True
## check118
rows parsed: 118 by group {'A': 72, 'B': 46}
source line holds Recorded: 118/118 | Reproduced found in 4-thread output: 118/118 | abs/rel as in table: 118/118 | within tolerance: 118/118
rows whose Reproduced value is absent from the 4-thread output: []
## check20 (the two MISMATCH lines are e-5 vs e-05 spelling; parsed values equal, full rounds to printed 20/20)
group C rows: 20 | printed value on the cited document line: 18/20 | full value present in the outputs: 20/20 | full rounds to printed: 20/20
  MISMATCH ('C48 024h T850 floor (K)', '8.967370964794e-05', '8.967370964794199e-05', 'RULES.md:37', False, True, True, '  **Value on the old C48 records: 8.967370964794e-5 K at day 1 and 1.073613320678e-4 K at day 3 ("about 1e-4 K").** The gate text says the floor is re-measured ')
  MISMATCH ('C48 072h T850 floor (K)', '1.073613320678e-04', '0.0001073613320678161', 'RULES.md:37', False, True, True, '  **Value on the old C48 records: 8.967370964794e-5 K at day 1 and 1.073613320678e-4 K at day 3 ("about 1e-4 K").** The gate text says the floor is re-measured ')
