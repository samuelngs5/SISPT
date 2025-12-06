%The code provides the detailed calculations Qfunction for 2-D brownian motion demonstrated in [1-2].
%The goal is to do joint localization and parameter estimation in single particle tracking.
%If you use this code for your work, please reference the literature [1-2].
%Welcome to leave any comments, feedbacks or questions to yelin@bu.edu
%
%WRITTEN BY: 
%  Ye(Clara) Lin @Andersson's Group, Boston University.
%
%REFERENCES:
%  [1] Lin, Ye, and Sean B. Andersson. "Expectation maximization based framework for joint localization and 
%      parameter estimation in single particle tracking from segmented images." PloS one 16.5 (2021): e0243115.
%      https://doi.org/10.1371/journal.pone.0243115
%  [2] Ashley, Trevor T., and Sean B. Andersson. "Method for simultaneous localization and parameter estimation 
%      in particle tracking experiments." Physical Review E 92.5 (2015): 052707.
% 
% Data AVAILABILITY: 
%  All simulation data can be found at Dryad (https://doi.org/10.5061/dryad.9w0vt4bf5).
% 
%INPUTS:
%  smoothed_weight: smoothed weights returned from particle smoother.
%  wtij: weights returned from particle smoother.
%  smoothPar: smoothed estimates of localization in x-y.
%  delta_t: time interval between two neighbor images.
% 
%OUTPUTS:

% 
%------------------------------------------------------------------------%
function est_D=em_computation(smoothed_weight, smoothPar, wtij, delta_t)
	[num_time_steps, num_particles]=size(smoothed_weight);
    D_a=0; D_b=0;
    for i=1:num_particles
        D_a=D_a+smoothed_weight(1,i)*smoothPar(1,i)^2;
    end
    for k=1:num_time_steps-1
       for i=1:num_particles
          for j=1:num_particles
              D_b=D_b+wtij(k,i,j)*(smoothPar(k+1,j)-smoothPar(k,i))^2;
          end
       end
    end
    est_D=(D_a+D_b)/(2*num_time_steps*delta_t);
end