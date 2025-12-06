%The code provides the detailed calculations of particle filter within 1 EM iteration.
%The goal is to do joint localization and parameter estimation in 2-D single particle tracking.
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
%  file_path: the path to import observations.
%  num_particles: number of Monte Carlo Samples used for particle filter.
%  Trial: The label of current dataset.
%  est_Dx: estimated Dx from last EM iteration.
%  est_Dy: estimated Dy from last EM iteration.
%  basics: basic parameter settings.
% 
%OUTPUTS:
%  wt_filtered_x: The monte carlo samples of x position before resampling, 
%                 of which filter weighted sum is the filtered x estimate,
%                 while the smooth weighted sum is the smoothed x estimate.
%  wt_filtered_y: In the same manner as above, but in y position.
%  filtered_x: The monte carlo samples of x position after resampling.
%  filtered_y: The monte carlo samples of y position after resampling.
%  weights: The importance weights.
%  probTrans: The transition probabilities which will be used for PS.
% 
%------------------------------------------------------------------------%
function [wt_filtered_x, wt_filtered_y, filtered_x, filtered_y, weights, probTrans]=particle_filter(file_path, num_particles, Trial, est_Dx, est_Dy, basics)
Nbgd=basics.Nbgd;
num_time_steps=basics.num_time_steps;
waveLength=basics.lambda_value;
NA=basics.NA;
delta_t=basics.delta_t;
scaled_intensity=basics.scaled_intensity;
x_center=basics.x_center;
y_center=basics.y_center;
boundaries=basics.boundaries;
num_pixels=basics.num_pixels;
denominator=(waveLength/(pi*NA))^2;
Qx=2*est_Dx*delta_t;
Qy=2*est_Dy*delta_t;
constantX=1/sqrt(2*pi*Qx);
constantY=1/sqrt(2*pi*Qy);
denominatorX=2*Qx;
denominatorY=2*Qy;
% make saving rooms
filtered_x=zeros(num_time_steps, num_particles);
filtered_y=zeros(num_time_steps, num_particles);
wt_filtered_x=zeros(num_time_steps, num_particles);
wt_filtered_y=zeros(num_time_steps, num_particles);
probTransX=zeros(num_time_steps, num_particles, num_particles);
probTransY=zeros(num_time_steps, num_particles, num_particles);
probTrans=zeros(num_time_steps, num_particles, num_particles);
lambda_pt=zeros(num_pixels, num_time_steps, num_particles);
weights=zeros(num_time_steps, num_particles);
lambda_intensity=zeros(num_pixels, num_time_steps, num_particles);
pos_temp=zeros(num_particles, num_pixels);
posProb=zeros(num_particles, num_time_steps);
% import measurement data
addpath(file_path);
sensor_position=csvread(['sensor_position_' num2str(Trial) '.csv']);
photon_observation=csvread(['photon_observation_' num2str(Trial) '.csv']);
% initialization
x0_position=-0.5+rand(1,num_particles);
y0_position=-0.5+rand(1,num_particles);
disp('        Start PF ...')
predX=x0_position;
predY=y0_position;
% start the initial PF
% compute posterior probability
parfor j=1:num_pixels
  for Par=1:num_particles
   % you can speedup the computation by using table lookup (or
   % interpolation) technique to avoid the following double integrations.
    tmp=@(t1,t2)exp(-(predX(Par)+x_center(j)-sensor_position(1,1)-t1).^2/denominator-(predY(Par)+y_center(j)-sensor_position(1,2)-t2).^2/denominator);
    lambda_pt(j,1,Par)=integral2(tmp,boundaries(1),boundaries(2),boundaries(3),boundaries(4));
  end
end
lambda_intensity(:,1,:)=scaled_intensity.*lambda_pt(:,1,:)+Nbgd;
for i=1:num_particles
  parfor j=1:num_pixels 
      pos_temp(i,j)=poisspdf(photon_observation(1,j),lambda_intensity(j,1,i));
   end
end
posProb(:,1)=prod(pos_temp,2); % join product along with the horizontal line
% compute importance weights
for i=1:num_particles
   weights(1,i)=posProb(i,1)/sum(posProb(:,1)); 
end
Index=sysresample(weights(1,:)); % systematic resampling, SR
wt_filtered_x(1,:)=predX;
wt_filtered_y(1,:)=predY;
filtered_x(1,:)=predX(Index);
filtered_y(1,:)=predY(Index);

% enter the remaining PF
for t=2:1:num_time_steps
   filtered_x(t,:)=filtered_x(t-1,:)+sqrt(Qx)*randn(1,num_particles);
   filtered_y(t,:)=filtered_y(t-1,:)+sqrt(Qy)*randn(1, num_particles);
   % compute transition probability
    for i=1:num_particles
       for j=1:num_particles
          probTransX(t,i,j)= constantX*exp(-(filtered_x(t,i)-wt_filtered_x(t-1,j))^2/denominatorX);
          probTransY(t,i,j)= constantY*exp(-(filtered_y(t,i)-wt_filtered_y(t-1,j))^2/denominatorY);
       end
    end
   probTrans(t,:,:)= probTransX(t,:,:).*probTransY(t,:,:);

% compute posterior probability
    parfor j=1:num_pixels
      for Par=1:num_particles
        tmp=@(t1,t2)exp(-(filtered_x(t,Par)+x_center(j)-sensor_position(t,1)-t1).^2/denominator-(filtered_y(t,Par)+y_center(j)-sensor_position(t,2)-t2).^2/denominator);
        lambda_pt(j,t,Par)=integral2(tmp,boundaries(1),boundaries(2),boundaries(3),boundaries(4));
      end
    end
    lambda_intensity(:,t,:)=scaled_intensity.*lambda_pt(:,t,:)+Nbgd;
    pos_temp=zeros(num_particles, num_pixels);
    for i=1:num_particles
       for j=1:num_pixels 
          pos_temp(i,j)= poisspdf(photon_observation(t,j),lambda_intensity(j,t,i)); 
          if isnan(pos_temp(i,j))
              pos_temp(i,j)=0.0;
          end
       end
    end
    posProb(:,t)=prod(pos_temp,2); % join product along with the horizontal line
    for i=1:num_particles
       weights(t,i)=posProb(i,t)/sum(posProb(:,t)); 
       if isnan(weights(t,i))
              weights(t,i)=1E-300;
       end
    end
    weights(t,:)=weights(t,:)./sum(weights(t,:));
    Index=sysresample(weights(t,:)); % systematic resampling
    wt_filtered_x(t,:)=filtered_x(t,:);
    wt_filtered_y(t,:)=filtered_y(t,:);
    temp_x=filtered_x(t,:);
    temp_y=filtered_y(t,:);
    filtered_x(t,:)=temp_x(Index);
    filtered_y(t,:)=temp_y(Index);
end


end
