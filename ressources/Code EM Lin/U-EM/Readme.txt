This folder [U-EM] contains the codes for running U-EM demonstrated in [1].
The goal is to do joint localization and parameter estimation in single particle tracking.
For the convenience of demonstration, no table lookup or interpolation technique is introduced here.
To speed up the calculation, we suggest using table lookup or interpolation to avoid double integration in UKF.
If you use this code for your work, please reference the literature [1].
Welcome to leave any comments, feedbacks or questions to yelin@bu.edu

WRITTEN BY: 
 Ye(Clara) Lin @Andersson's Group, Boston University.

REFERENCES:
 [1] Lin, Ye, and Sean B. Andersson. "Expectation maximization based framework for joint localization and 
     parameter estimation in single particle tracking from segmented images." PloS one 16.5 (2021): e0243115.
     https://doi.org/10.1371/journal.pone.0243115

DATA SOURCE: 
 All simulation data can be found at Dryad (https://doi.org/10.5061/dryad.9w0vt4bf5).

CODE STRUCTURE:

                           ---- basic_settings.m 
                          |
    main_ukf_uks_em.m ----|                                   ---- ukf_25p.m 
                          |                                  | 
                           ---- ukf_uks_implementation.m ----|
                                                             |
                                                              ---- uks_25p.m 

