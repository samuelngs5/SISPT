%The code provides the detailed calculations by SMC-EM demonstrated in [1-2].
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
%  num_trials: number of datasets you would like to run.
%  Nbgd: background noise rate.
%  peak_intensity: signal level, s.t. SBR=peak_intensity/Nbgd;
%  num_particles: number of Monte Carlo samples used for SMC-EM method.
%  num_iterationEM: number of EM iterations.
% 
%OUTPUTS:
%  rmse: root mean square error (RMSE).
%  est_Dx_all: estimated diffusion coefficient in x position.
%  est_Dy_all: esitimated diffusion coefficient in y position.
%  est_x_all: smoothed estimated localization in x.
%  est_y_all: smoothed estimated lcoalization in y.
% 
%EXAMPLE:
%   We would like to run SMC-EM with 100 Monte Carlo samples for 10 EM iterations 
%   on 100 datasets, with the background noise of 10 counts, and the signal rate of 100.
%   Then we just run directly as follows:  
%       main_smc_em(100, 10, 100, 100, 10)
%  
%------------------------------------------------------------------------%

function main_smc_em(num_trials, Nbgd, peak_intensity, num_particles, numEM)
basics=basic_settings(Nbgd, peak_intensity);
delta_t=basics.delta_t;
num_time_steps=basics.num_time_steps;
num_states=basics.num_states;
file_path=['../type1_data_with_different_N_G/N' num2str(Nbgd) 'G' num2str(peak_intensity) 'Image100/'];
addpath(file_path);
xT=load('x_ground_truth.mat');  
yT=load('y_ground_truth.mat');
x_ground_truth=xT.est_x_ground_truth;
y_ground_truth=yT.est_y_ground_truth;
est_x_all=zeros(num_trials, num_time_steps);
est_y_all=zeros(num_trials, num_time_steps);
rmse=zeros(num_states,num_trials);
est_Dx_all=zeros(num_trials,numEM+1);
est_Dy_all=zeros(num_trials,numEM+1);

for Trial=1:num_trials
    % randomly initialized the unknown diffusion coefficients.
    DiffCoeff0=unifrnd(0.015, 0.05, 1, num_states);
    est_Dx=DiffCoeff0(1);    
    est_Dy=DiffCoeff0(2);
    est_Dx_all(Trial,1)=est_Dx;   
    est_Dy_all(Trial,1)=est_Dy;
    disp(['Trial # ' num2str(Trial) ': Dx0=' num2str(est_Dx) ', Dy0=' num2str(est_Dy)]);
    for e=1:numEM
        % PF and PS
        [wt_filtered_x, wt_filtered_y, ~, ~, weights, probTrans]=particle_filter(file_path, num_particles, Trial, est_Dx, est_Dy, basics);
        [smoothed_weight, wtij]=backward_smoother(weights, probTrans);
        % Max Q function
        est_Dx=em_computation(smoothed_weight, wt_filtered_x, wtij, delta_t);
        est_Dy=em_computation(smoothed_weight, wt_filtered_y, wtij, delta_t);
        disp(['     EM Iteration No.' num2str(e) ': Est.Dx= ' num2str(est_Dx) ', Est.Dy= ' num2str(est_Dy)]);
        est_Dx_all(Trial,e+1)=est_Dx;
        est_Dy_all(Trial,e+1)=est_Dy;
    end
    disp('     Compute RMSE');
    est_x=sum(wt_filtered_x.*smoothed_weight,2);
    rmse_x=sqrt(sum((x_ground_truth(Trial,1:num_time_steps)-est_x').^2)/num_time_steps);
    est_y=sum(wt_filtered_y.*smoothed_weight,2);
    rmse_y=sqrt(sum((y_ground_truth(Trial,1:num_time_steps)-est_y').^2)/num_time_steps);
    rmse(:,Trial)=[rmse_x;rmse_y];
    est_x_all(Trial,:)=est_x';
    est_y_all(Trial,:)=est_y';
end

saveDirPS = ('Results_SMC_EM/');
mkdir(saveDirPS);
estPS_rmse_save_name=(['./results_SMC_EM/rmse_PS_N' num2str(Nbgd) 'G' num2str(peak_intensity) '.mat']); save(estPS_rmse_save_name, 'rmse');
est_x_save_name=(['./results_SMC_EM/est_x_all_N' num2str(Nbgd) 'G' num2str(peak_intensity) '.mat']); save(est_x_save_name, 'est_x_all');
est_y_save_name=(['./results_SMC_EM/est_y_all_N' num2str(Nbgd) 'G' num2str(peak_intensity) '.mat']); save(est_y_save_name, 'est_y_all');
estDx_save_name=(['./results_SMC_EM/est_Dx_all_N' num2str(Nbgd) 'G' num2str(peak_intensity) '.mat']); save(estDx_save_name, 'est_Dx_all');
estDy_save_name=(['./results_SMC_EM/est_Dy_all_N' num2str(Nbgd) 'G' num2str(peak_intensity) '.mat']); save(estDy_save_name, 'est_Dy_all');
disp('DONE!');

end
