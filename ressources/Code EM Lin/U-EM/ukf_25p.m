function [prediction_x,prediction_covariance_x,est_xf,covar_xf,D]=ukf_25p(tuning_parameter, basics,fstate,sensor, est_xf, covar_xf, measurement, Q, R)
%The code implements UKF of UEM demonstrated in [1]. All mathematical demonstration of U-EM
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
%  tuning_parameter: [alpha, ki, beta].
%  basics:           basic parameter settings.
%  fstate:           dynamic equation for motion without noise.
%  sensor:           sensor position. 
%  est_xf:           state estimate.
%  covar_xf:         state covariance.
%  measurement:      current measurement.
%  Q:                process noise covariance.
%  R:                measurement noise covariance.
% 
%OUTPUTS:
%  prediction_x: predicted mean state, see Eq.(5) in S1 Text of [1].
%  prediction_covariance_x: predicted mean covariance.
%  est_xf:  filtered state estimate "m_{k|k}" after unscented kalman filter.
%  covar_xf: state covariance of "P_{k|k}" via filtered estimated state.
%  D: weighted mean covariance that will be used in URTSS.
%  
%------------------------------------------------------------------------%

alpha=tuning_parameter(1); 
ki=tuning_parameter(2);                            
beta=tuning_parameter(3);  
num_states=basics.num_states;                                
lambda=alpha^2*(num_states+ki)-num_states;           
scaling_factor=num_states+lambda;                                 
weights_mean=[lambda/scaling_factor 0.5/scaling_factor+zeros(1,2*num_states)]; % weights for means
weights_covariance=weights_mean;
weights_covariance(1)=weights_covariance(1)+(1-alpha^2+beta);                  % weights for covariance
scaling_factor=sqrt(scaling_factor);

X=sigmas(est_xf,covar_xf,scaling_factor);                                      % generate sigma points around est_xf
[prediction_x,~,prediction_covariance_x,X2]=unscented_transform_process(fstate,X,weights_mean,weights_covariance,num_states,Q); 
D=weights_covariance.*(X-est_xf)*X2';
XX1=sigmas(prediction_x,prediction_covariance_x,scaling_factor);               % sigma points around prediction_x
XX2=XX1-prediction_x(:,ones(1,size(XX1,2)));                                                                                      
[prediction_y,~,prediction_covariance_y,Z2]=unscented_transform_measurement(sensor, basics,XX1,weights_mean,weights_covariance,R); 
C=weights_covariance.*XX2*Z2';                                                
K=C*inv(prediction_covariance_y);
est_xf=prediction_x+K*(measurement-prediction_y);                                 
covar_xf=prediction_covariance_x-K*prediction_covariance_y*K';   

end

function [prediction_state,prediction_smapling_points,prediction_covariance,prediction_deviations]=unscented_transform_process(f,sigma_points,weights_mean,weights_covariance,n,Q)
%Unscented Transformation of process
%        f: function of process without noise
%        n: num of states
%        Q: motion covariance 
L=2*n+1;
prediction_state=zeros(n,1);
prediction_smapling_points=zeros(n,L);
for k=1:L                   
    prediction_smapling_points(:,k)=f(sigma_points(:,k));       
    prediction_state=prediction_state+weights_mean(k).*prediction_smapling_points(:,k);       
end
prediction_deviations=prediction_smapling_points-prediction_state(:,ones(1,L));
prediction_covariance=prediction_deviations*diag(weights_covariance)*prediction_deviations'+Q;   
end

function [prediction_state,prediction_sampling_points,prediction_covariance,prediction_deviations]=unscented_transform_measurement(sensor, basics,sigma_points,weights_mean,weights_covariance,R)
%Unscented Transformation of measurement
boundaries=basics.boundaries;
x_center=basics.x_center;
y_center=basics.y_center;
denominator=basics.denominator;
Nbgd=basics.Nbgd;
L=2*basics.num_states+1;
num_pixels=basics.num_pixels;
scaled_intensity=basics.scaled_intensity;
prediction_sampling_points=zeros(num_pixels, L);
for i=1:L    
    for j=1:num_pixels 
       % you can speedup the computation by using table lookup (or
       % interpolation) technique to avoid the following double integration.
       hmeas=@(t1,t2)exp(-(sigma_points(1,i)+x_center(j)-sensor(1)-t1).^2/denominator-(sigma_points(2,i)+y_center(j)-sensor(2)-t2).^2/denominator);
       prediction_sampling_points(j,i)=integral2(hmeas,boundaries(1),boundaries(2),boundaries(3),boundaries(4));
    end
end
sampling_intensity=scaled_intensity.*prediction_sampling_points+Nbgd;
prediction_sampling_points=sampling_intensity;
prediction_sampling_points=2.*sqrt(prediction_sampling_points+0.375);   % Anscombe transformation
% prediction_sampling_points=sqrt(prediction_sampling_points+1)+sqrt(prediction_sampling_points);   % Freeman Tukey transformation
prediction_state_tmp=weights_mean.*prediction_sampling_points;
prediction_state=sum(prediction_state_tmp,2);
prediction_deviations=prediction_sampling_points-prediction_state;
prediction_covariance=weights_covariance.*prediction_deviations*prediction_deviations'+R.*eye(25);
end

function X=sigmas(x,P,c)
%Generate sigma points around reference point
%Inputs:
%       x: reference point
%       P: covariance
%       c: coefficient
%Output:
%       X: Sigma points

n=length(x);
P_diag=diag(P);
for i=1:n
   if P_diag(i)<=0
       P_diag(i)=1e-12;
   end
end
P=diag(P_diag); % x and y are independent.
A = c*sqrt(P)'; 
Y = x(:,ones(1,numel(x)));
X =[x Y+A Y-A];
end
