%The code implements UKF and URTSS within one iteration of EM. All mathematical demonstration of U-EM
%can be found at supplemental material S1 Text1 of [1]. If you use this code for your work, please 
%reference the literature [1]. Welcome to leave any comments, feedbacks or questions to yelin@bu.edu
%
%WRITTEN BY: 
%  Ye(Clara) Lin @Andersson's Group, Boston University.
%
%REFERENCES:
%  [1] Lin, Ye, and Sean B. Andersson. "Expectation maximization based framework for joint localization and 
%      parameter estimation in single particle tracking from segmented images." PloS one 16.5 (2021): e0243115.
%      https://doi.org/10.1371/journal.pone.0243115
% 
%
%INPUTS:
%  estimation_position: estimated position from previous EM iteration.
%  sensor:              sensor positions.
%  photon_observation:  observations where the 25 entries in each row are the photon counts 
%                       from the 5-by-5 pixel array, organized starting from the top-left pixel, 
%                       going horizontally across the top five pixels, and continuing to the bottom right pixel.
%  basics:              basic parameter settings.
%  Q:                   state covariance from previous EM iteration.
% 
%OUTPUTS:
%  estimate_position_ukf:        filtered estimates of location.
%  smoothed_estimation_position: smoothed estimates of location.
%  smoothed_covariance:          smoothed covariance.
%  G:                            temporary item for the propagation of URTSS, see Eq.(12)-(13) in S1 Text 1.
% 
%------------------------------------------------------------------------%
function [estimate_position_ukf, smoothed_estimation_position,smoothed_covariance,G]=ukf_uks_implementation(estimation_position,sensor, photon_observation, basics, Q)
num_states=basics.num_states; 
num_time_steps=basics.num_time_steps;

% You'll need the following infomation if you choose Gaussian approxiamtion 
% rather than Anscombe or Freeman Tukey transformation.
% num_pixels=basics.num_pixels;
% x_center=basics.x_center;
% y_center=basics.y_center;
% tmp_R=zeros(num_pixels,num_time_steps);
% Nbgd=basics.Nbgd;
% scaled_intensity=basics.scaled_intensity;
% boundaries=basics.boundaries;


% Parameter settings [alpha, ki, beta] for UKF.
% alpha: determines the spread of the sigma points around reference point
% ki:    is a secondary scaling parameter which is usually set to 0
% beta:  is to incoporate prior knowlege of the distribution of x
% [alpha, ki, beta]=[1, 0, 2] is usually working well in this work, it
% sometimes needs tunning for large D.
tuning_parameter=[1, 0, 2]; 
fstate=@(x) [x(1);x(2)];                                % state equations
estimation_covariance = diag(Q);                        % initial state covariance, shrink to 2*1
inits=[estimation_position,estimation_covariance];      % [m0,P0]
estimate_position_ukf = zeros(num_states,num_time_steps);        
prediction_position_all=zeros(num_states, num_time_steps);
prediction_covariance_position_all=zeros(num_states, num_time_steps);
estimated_covariance_all=zeros(num_states, num_time_steps);
D_all=cell(num_time_steps,1);

for k=1:num_time_steps
  z=photon_observation(k,:)'; 
% ----- Anscombe Transformation ----- % 
  z=2.*sqrt(z+0.375);
  R=1;
  
% ---- Freeman Tukey Transformation --- % 
%   z=sqrt(z)+sqrt(z+1);   
%   R=1;

% ---- Gaussian Approximation ----- %
%   for j=1:num_pixels 
%     tmp=@(t1,t2)exp(-(estimation_position(1)+x_center(j)-sensorPosition(1)-t1).^2/denominator-(estimation_position(2)+y_center(j)-sensorPosition(2)-t2).^2/denominator);
%     tmp_R(j,k)=integral2(tmp,boundaries(1),boundaries(2),boundaries(3),boundaries(4));
%   end
% R=scaled_intensity.*tmp_R(:,k)+Nbgd;

% Load sensor positions [xs, ys]
  sensorPosition=[sensor(k,1),sensor(k,2)];

% Using the traditional version of UKF
  [prediction_position, prediction_covariance_position, estimation_position, estimation_covariance, D] = ukf_25p(tuning_parameter,basics,fstate,sensorPosition, estimation_position,estimation_covariance,z,Q,R);    % implement unscented kalman filter
  estimate_position_ukf(:,k) = estimation_position;                
  prediction_position_all(:,k)=prediction_position;
  prediction_covariance_position_all(:,k)=diag(prediction_covariance_position); % shrink diagnal covariance as 2*1 at k
  estimated_covariance_all(:,k)=diag(estimation_covariance); % shrink 2*2 matrix as 2*1, since only diagnal values are useful
  D_all{k}=D; 
end

% Implement URTSS
[smoothed_estimation_position,smoothed_covariance,G]=uks_25p(basics, inits, prediction_position_all, prediction_covariance_position_all, estimate_position_ukf, estimated_covariance_all, D_all);

end

