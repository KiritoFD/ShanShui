# P2 Mechanism Probing Report (`P2_MECHANISM_REPORT.md`)

- **Elapsed Hours**: 0.86h

## Five-Gate Linear Probe Leaderboard

probe,n_samples,n_features,gate1_within_arm_rho,gate2_loao_rho,gate3_lso_rho
P2_Probe1_Regional,96,7,0.7501,0.734,0.6981
P2_Probe2_HFSep,96,4,0.8294,0.8339,0.8171
P2_Probe3_Manifold,96,2,0.2065,0.3953,0.2202
P2_All_Explicit,96,7,0.7018,0.7628,0.6814


## Probe 2 Negative Controls

case,p1_adj_density_jump,p2_rb_inherit,p2_cross_scale_ratio
neg_blur,0.0093,0.7005,0.028
neg_rand_tex,0.0398,0.9355,0.1094
neg_warp,0.0264,0.3352,0.0821
real,0.0266,1.0,0.0918


## Spatiotemporal Fork Interventions (F0-F3)

arm,s_rel,r_inherit,p1_adj_density_jump,p1_void_complexity
F0_keep_all,0.7694,-0.0024,0.0179,5.2091
F1_release_all,0.766,-0.0074,0.0167,5.2469
F2_keep_anchor,0.7661,-0.007,0.0165,5.2387
F3_keep_void,0.7643,-0.0066,0.0166,5.1852


## Independent 12-Source Validation

arm,q_cont_auth,s_rel,r_inherit
V_baseline_Rfull,1.0,0.7412,-0.006
V_spatiotemporal_F2,1.0,0.7354,-0.0045

