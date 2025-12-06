%The code provides the detailed calculations of particle smoother within one EM demonstrated in [1] and [2].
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
%  weights: The importance weights returned from particle filter.
%  probTrans: The transition probabilities returned from particle filter.
% 
%OUTPUTS:
%  smoothed_weight: smoothed weights used for estimating smoothed position and for calculating Q function.
%  wtij: weights used for calculating Q function.
% 
%------------------------------------------------------------------------%
function [smoothed_weight, wtij]=backward_smoother(weights, probTrans)
[num_time_steps, num_particles]=size(weights);
smoothed_weight=zeros(num_time_steps, num_particles);
smoothed_weight(num_time_steps,:)=weights(num_time_steps,:);
wtij=zeros(num_time_steps, num_particles, num_particles);
disp('        Start PS ...');
for t=num_time_steps-1:-1:1
   for i=1:num_particles
       sum_temp=0;
       for k=1:num_particles
           v_tk=0;
           for j=1:num_particles
               v_tk=v_tk+weights(t,j)*probTrans(t+1,k,j);
           end
          sum_temp=sum_temp+smoothed_weight(t+1,k)*probTrans(t+1,k,i)/v_tk;
       end
      smoothed_weight(t,i)=weights(t,i)*sum_temp;
   end

   for i=1:num_particles
      for j=1:num_particles
          denominator=0;
          for m=1:num_particles
              denominator=denominator+weights(t,m)*probTrans(t+1,j,m);
          end
         wtij(t,i,j)=weights(t,i)*smoothed_weight(t+1,j)*probTrans(t+1,j,i)/denominator; 
      end
   end
end

end