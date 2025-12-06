%The code implements URTSS of UEM demonstrated in [1]. All mathematical demonstration of U-EM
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
%  basics:                    basic parameter settings.
%  inits:                     initial state mean and covariance.
%  prediction_position_all:   predicted mean state for all timesteps.
%  prediction_covariance_all: predicted covariance (diagonal elements) for all timesteps.
%  estimate_position_ukf:     filtered estimate of the positions.
%  estimated_covariance_all:  filtered estimate of the covariance.
%  D_all:                     weighted mean covariance for all timesteps.
% 
%OUTPUTS:
%  smoothed_est_position: smmothed estimate of localization.
%  smoothed_covariance:   smmothed estimate of covariance.
%  G: temporary item for the propagation of URTSS, see Eq.(12) in S1 Text 1.
% 
%------------------------------------------------------------------------%
function [smoothed_est_position,smoothed_covariance,G]=uks_25p(basics, inits, prediction_position_all, prediction_covariance_all, estimate_position_ukf, estimated_covariance_all, D_all)
num_time_steps=basics.num_time_steps;
num_states=basics.num_states;                                           
m0=inits(:,1);
P0=inits(:,2);
smoothed_est_position=zeros(num_states, num_time_steps+1);
smoothed_est_position(:,num_time_steps+1)=estimate_position_ukf(:,num_time_steps); % m0,m1,...m100
smoothed_covariance=zeros(num_states, num_time_steps+1);
smoothed_covariance(:,num_time_steps+1)=estimated_covariance_all(:,num_time_steps);% P0,P1,...,P100
G=cell(num_time_steps,1); % G{0},G{1},...,G{99}
for k=num_time_steps:-1:2
    D=[D_all{k}];
    Gain=real(D/(diag(prediction_covariance_all(:,k))));
    G{k}=Gain;
    smoothed_est_position(:,k)=estimate_position_ukf(:,k-1)+Gain*(smoothed_est_position(:,k+1)-prediction_position_all(:,k));
    temp_smoothed_covariance=diag(estimated_covariance_all(:,k))+Gain*diag((smoothed_covariance(:,k+1)-prediction_covariance_all(:,k)))*Gain';
    smoothed_covariance(:,k)=diag(temp_smoothed_covariance); % shrink it to 2*1
end
G{1}=[D_all{1}]/(diag(prediction_covariance_all(:,1)));
smoothed_est_position(:,1)=m0+[G{1}]*(smoothed_est_position(:,2)-prediction_position_all(:,1));
smoothed_covariance0=diag(P0)+[G{1}]*diag((smoothed_covariance(:,2)-prediction_covariance_all(:,1)))*Gain';
smoothed_covariance(:,1)=diag(smoothed_covariance0);
end
