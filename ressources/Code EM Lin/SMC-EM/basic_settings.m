%The code defines the basic parameter settings for single particle
%tracking. Except the input variables, other parameter settings are exactly
%the same as TABLE 1 of [1].If you use this code for your work, please 
%reference the literature [1].Welcome to leave any comments, feedbacks or 
%questions to yelin@bu.edu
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
%  Nbgd: background noise rate.
%  peak_intensity: signal level, s.t. SBR=peak_intensity/Nbgd;
% 
%OUTPUTS:
%  basics: the basic parameter settings to implement the entire U-EM.
% 
%EXAMPLE:
%   Based on the basic parameter settings in TABLE 1 of [1],we would like 
%   to run UEM for 10 EM iterations on 100 datasets, the background noise 
%   is 10 counts, while the signal rate is 100. Then we run 
%       main_ukf_uks_em(100,10,100,10)
%  
%------------------------------------------------------------------------%

function basics=basic_settings(Nbgd, peak_intensity)
basics.Nbgd=Nbgd;                          % background noise rate.
basics.peak_intensity=peak_intensity;      % signal rate.
basics.num_time_steps=100;                 % each dataset contains 100 images.
basics.delta_t=0.1;                        % 10 images were generated per second.
basics.num_pixels=25;                      % 5-by-5 pixels.
basics.num_states=2;                       % location in x-y plane.
basics.delta_x=0.1;                        % width of each pixel [um].
basics.delta_y=0.1;                        % height of each pixel[um].
basics.boundaries=0.5.*[-basics.delta_x, basics.delta_x, -basics.delta_y, basics.delta_y];  % used for convenient computation in double integration.
basics.lambda_value=0.54;                  % emission wavelength [um].
basics.NA=1.2;                             % numerical aperture.
basics.scaled_intensity=basics.peak_intensity/(basics.delta_x*basics.delta_y);
basics.denominator=(basics.lambda_value/(pi*basics.NA))^2;
load('x_center.mat');
load('y_center.mat');
basics.x_center=x_center; % [um]
basics.y_center=y_center; % [um]
end
