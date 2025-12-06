%The code provides the detailed calculations by U-EM demonstrated in [1].
%The goal is to do joint localization and parameter estimation in single particle tracking.
%If you use this code for your work, please reference the literature [1].
%Welcome to leave any comments, feedbacks or questions to yelin@bu.edu
%
%WRITTEN BY: 
%  Ye(Clara) Lin @Andersson's Group, Boston University.
%
%REFERENCES:
%  [1] Lin, Ye, and Sean B. Andersson. "Expectation maximization based framework for joint localization and 
%      parameter estimation in single particle tracking from segmented images." PloS one 16.5 (2021): e0243115.
%      https://doi.org/10.1371/journal.pone.0243115
% 
% Data AVAILABILITY: 
%  All simulation data can be found at Dryad (https://doi.org/10.5061/dryad.9w0vt4bf5).
% 
%INPUTS:
%  num_trials: number of datasets you would like to run.
%  Nbgd: background noise rate.
%  peak_intensity: signal level, s.t. SBR=peak_intensity/Nbgd;
%  num_iterationEM: number of EM iterations.
% 
%OUTPUTS:
%  rmse_uks: root mean square error (RMSE).
%  Dx_all: estimated diffusion coefficient in x position.
%  Dy_all: esitimated diffusion coefficient in y position.
%  est_x_all: smoothed estimated localization in x.
%  est_y_all: smoothed estimated lcoalization in y.
% 
%EXAMPLE:
%   We would like to run UEM for 10 EM iterations on 100 datasets, 
%   the background noise is 10 counts, while the signal rate is 100.
%   Then we just run directly as follows:  
%       main_ukf_uks_em(100,10,100,10)
%  
%------------------------------------------------------------------------%

function main_ukf_uks_em(num_trials, Nbgd, peak_intensity, num_iterationEM)
    basics=basic_settings(Nbgd, peak_intensity);
    num_time_steps=basics.num_time_steps;
    basics.Nbgd=Nbgd;
    delta_t=basics.delta_t;
    num_states=basics.num_states;
    % set storage room.
    rmse_uks=zeros(num_states, num_trials); % unit - um; 1st row is rmse in x; 2nd row is rmse in y.
    Dx_all=zeros(num_trials, num_iterationEM+1); % unit - um^2/s.
    Dy_all=zeros(num_trials, num_iterationEM+1);
    est_x_all=zeros(num_trials, num_time_steps); % unit - um.
    est_y_all=zeros(num_trials, num_time_steps);
    % add path.
    addpath(['../type1_data_with_different_N_G/N' num2str(Nbgd) 'G' num2str(peak_intensity) 'Image100/']);
    xT=load('x_ground_truth.mat'); 
    yT=load('y_ground_truth.mat'); 
    x_ground_truth=xT.est_x_ground_truth;
    y_ground_truth=yT.est_y_ground_truth;

    for Trial=1:num_trials
        % randomly initialized the unknown diffusion coefficients.
        DiffCoeff0=unifrnd(0.015, 0.05, 1, num_states);         
        Q=diag(2.*delta_t.*DiffCoeff0);
        % randomly initialized the unknown positions.
        estimation_position=[unifrnd(-0.05, 0.05);unifrnd(-0.05, 0.05)]; 
        sensor=csvread(['sensor_position_' num2str(Trial) '.csv']);
        photon_observation=csvread(['photon_observation_' num2str(Trial) '.csv']); % load photon I_{p,t} (100*25)
        Dx_all(Trial,1)=DiffCoeff0(1);    
        Dy_all(Trial,1)=DiffCoeff0(2);
        disp(['Begin Trial #' num2str(Trial) ', Dx0=' num2str(DiffCoeff0(1)) ', Dy0=' num2str(DiffCoeff0(2))])
        for e=1:num_iterationEM
            [~,smoothed_estimation_position,smoothed_covariance,G]=ukf_uks_implementation(estimation_position, sensor, photon_observation, basics, Q);
            temp_Q=zeros(num_states, num_states);  
            for k=2:num_time_steps+1
                pd=smoothed_estimation_position(:,k)-smoothed_estimation_position(:,k-1);
                temp_Q=temp_Q+pd*pd'+diag(smoothed_covariance(:,k-1)+smoothed_covariance(:,k))-diag(smoothed_covariance(:,k))*[G{k-1}]'-[G{k-1}]*diag(smoothed_covariance(:,k));
            end
            Q=(temp_Q)./num_time_steps;
            Dxy=diag(Q./(2*delta_t)); % [Dx; Dy]
            Dx_all(Trial,e+1)=Dxy(1);
            Dy_all(Trial,e+1)=Dxy(2);
            disp(['    EM #' num2str(e) ',  Est.Dx is ' num2str(Dxy(1)) ',   Est.Dy is ' num2str(Dxy(2))]);
        end
        est_x_all(Trial,:)=smoothed_estimation_position(1,2:num_time_steps+1);
        est_y_all(Trial,:)=smoothed_estimation_position(2,2:num_time_steps+1);
        position=[x_ground_truth(Trial,:);y_ground_truth(Trial,:)];

        % RMSE for smoothed estimation in x, y position
        se_uks_x=sum((position(1,:)-smoothed_estimation_position(1,2:num_time_steps+1)).^2);
        rmse_uks(1,Trial)=sqrt(se_uks_x/num_time_steps);
        se_uks_y=sum((position(2,:)-smoothed_estimation_position(2,2:num_time_steps+1)).^2);
        rmse_uks(2,Trial)=sqrt(se_uks_y/num_time_steps);
    end

    % create repository to store outcome
    mkdir (['UEM_N' num2str(Nbgd) 'G' num2str(peak_intensity)]);
    % store parameter estimation results.
    Dx_est_save_name=(['./UEM_N' num2str(Nbgd) 'G' num2str(peak_intensity) '/Dx_Nbgd_' num2str(Nbgd) '_G_' num2str(peak_intensity) '.mat']);
    save(Dx_est_save_name, 'Dx_all');
    Dy_est_save_name=(['./UEM_N' num2str(Nbgd) 'G' num2str(peak_intensity) '/Dy_Nbgd_' num2str(Nbgd) '_G_' num2str(peak_intensity) '.mat']);
    save(Dy_est_save_name, 'Dy_all');
    % store localization results.
    rmse_smoothed_save_name=(['./UEM_N' num2str(Nbgd) 'G' num2str(peak_intensity) '/rmse_Nbgd_' num2str(Nbgd) '_G_' num2str(peak_intensity) '.mat']);
    save(rmse_smoothed_save_name, 'rmse_uks');
    smoothed_estPositionX_save_name=(['./UEM_N' num2str(Nbgd) 'G' num2str(peak_intensity) '/est_x_all.mat']);
    save(smoothed_estPositionX_save_name, 'est_x_all');
    smoothed_estPositionY_save_name=(['./UEM_N' num2str(Nbgd) 'G' num2str(peak_intensity) '/est_y_all.mat']);
    save(smoothed_estPositionY_save_name, 'est_y_all');

    disp('FINISH ALL!');
end
