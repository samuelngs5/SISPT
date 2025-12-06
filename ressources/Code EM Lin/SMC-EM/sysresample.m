% This function is referred from Schön, Thomas B., Adrian Wills, and Brett Ninness. "System identification of nonlinear state-space models." Automatica 47.1 (2011): 39-49.
% https://www.sciencedirect.com/science/article/pii/S0005109810004279
function i=sysresample(q)
qc=cumsum(q);    M=length(q);
us=rand(1); 
u=([0:M-1]+us)/M;
i=zeros(1,M);    k=1;
for j=1:M
  while (qc(k)<u(j))
    k=k+1;
  end
  i(j)=k;
end
end