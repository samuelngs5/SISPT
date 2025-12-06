This folder [SMC-EM] contains the codes for running SMC-EM demonstrated in [1-2].
The goal is to do joint localization and parameter estimation in 2-D single particle tracking.
For the convenience of demonstration, no table lookup or interpolation technique is introduced here.
To speed up the calculation, we suggest using parallel computation, table lookup or interpolation 
to avoid double integration for calculating poisson rate.
If you use this code for your work, please reference the literature [1-2].
Welcome to leave any comments, feedbacks or questions to yelin@bu.edu

WRITTEN BY: 
 Ye(Clara) Lin @Andersson's Group, Boston University.

REFERENCES:
 [1] Lin, Ye, and Sean B. Andersson. "Expectation maximization based framework for joint localization and 
     parameter estimation in single particle tracking from segmented images." PloS one 16.5 (2021): e0243115.
     https://doi.org/10.1371/journal.pone.0243115
 [2] Ashley, Trevor T., and Sean B. Andersson. "Method for simultaneous localization and parameter estimation 
     in particle tracking experiments." Physical Review E 92.5 (2015): 052707.

DATA SOURCE: 
 All simulation data can be found at Dryad (https://doi.org/10.5061/dryad.9w0vt4bf5).

CODE STRUCTURE:                               

                           ---- basic_settings.m
                          |                       
                          |---- particle_filter.m ----|---- sysresample.m 
       main_smc_em.m ---- |  
                          |---- backward_smoother.m
                          |
                           ---- em_computation.m
