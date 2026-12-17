function out = cd_estimator(cmd, varargin)
%CD_ESTIMATOR Shared residual estimator + Dorfler marking.
%   eta2 = cd_estimator('estimate', node, elem, u, cfg, grf, beta)
%   marked = cd_estimator('mark', eta2, theta)
switch lower(cmd)
    case 'estimate'
        out = residualEstimatorCD(varargin{1}, varargin{2}, varargin{3}, ...
            varargin{4}.epsilon, varargin{6}, varargin{5});
    case 'mark'
        out = dorflerMark(varargin{1}, varargin{2});
    otherwise
        error('cd_estimator:UnknownCmd','Unknown command %s.',cmd);
end
end
function eta2=residualEstimatorCD(node,elem,u,epsilon,beta,grf)

nT=size(elem,1);

[area,gradX,gradY,hK]=allElementGeometry(node,elem);

u1=u(elem(:,1));
u2=u(elem(:,2));
u3=u(elem(:,3));

gradUx=gradX(:,1).*u1+gradX(:,2).*u2+gradX(:,3).*u3;
gradUy=gradY(:,1).*u1+gradY(:,2).*u2+gradY(:,3).*u3;

advU=beta(1)*gradUx+beta(2)*gradUy;

lambdaQ=[2/3 1/6 1/6;
         1/6 2/3 1/6;
         1/6 1/6 2/3];

P1=node(elem(:,1),:);
P2=node(elem(:,2),:);
P3=node(elem(:,3),:);

resL2=zeros(nT,1);

for q=1:3

    Xq=lambdaQ(q,1)*P1+lambdaQ(q,2)*P2+lambdaQ(q,3)*P3;

    fq=cd_grf('eval',grf,Xq(:,1),Xq(:,2));

    Rq=fq-advU;

    resL2=resL2+area/3.*Rq.^2;
end

eta2=hK.^2.*resL2;

[edges,adj1,adj2]=edgeAdjacency(elem);

% Vectorized interior-edge flux jumps.  Boundary edges have adj2==0 and
% contribute nothing, exactly as in the original edge-by-edge loop.
interior=adj2>0;
if any(interior)
    interiorEdges=edges(interior,:);
    K1=adj1(interior);
    K2=adj2(interior);

    tangent=node(interiorEdges(:,2),:)-node(interiorEdges(:,1),:);
    hE=sqrt(sum(tangent.^2,2));
    if any(hE<=0)
        error('Degenerate edge detected in residual estimator.');
    end

    normalX=tangent(:,2)./hE;
    normalY=-tangent(:,1)./hE;
    jump=epsilon*( ...
        (gradUx(K1)-gradUx(K2)).*normalX+ ...
        (gradUy(K1)-gradUy(K2)).*normalY);
    contribution=hE.^2.*jump.^2;

    eta2=eta2+accumarray( ...
        [K1;K2],0.5*[contribution;contribution], ...
        [nT,1],@sum,0);
end

if any(~isfinite(eta2))
    error('Residual estimator contains NaN or Inf.');
end

eta2=max(eta2,0);

end

%% =====================================================================
%                          Dörfler marking
% ======================================================================


function marked=dorflerMark(eta2,theta)
% Same descending-prefix design:
% sum_{K in M} eta_K^2 >= theta sum_K eta_K^2.

if any(~isfinite(eta2))
    error('Dorfler input contains NaN or Inf.');
end

total=sum(eta2);
marked=false(size(eta2));

if total<=0 || ~isfinite(total)
    [~,id]=max(eta2);
    marked(id)=true;
    return;
end

[vals,ids]=sort(eta2,'descend');
m=find(cumsum(vals)>=theta*total,1,'first');

marked(ids(1:m))=true;

end

%% =====================================================================
%                             TRUE NVB
% ======================================================================


function [edges,adj1,adj2]=edgeAdjacency(elem)

nT=size(elem,1);

E=[sort(elem(:,[1 2]),2);
   sort(elem(:,[2 3]),2);
   sort(elem(:,[3 1]),2)];

owner=[(1:nT)';(1:nT)';(1:nT)'];

[edges,~,ic]=unique(E,'rows');

nEdges=size(edges,1);
adj1=accumarray(ic,owner,[nEdges,1],@min,0);
adj2=accumarray(ic,owner,[nEdges,1],@max,0);

% A boundary edge has one owner, so min and max coincide.  Preserve the
% original convention adj2==0 for boundary edges.
adj2(adj2==adj1)=0;

end

%% =====================================================================

function bnd=boundaryNodesFromElem(elem)

edges=sort([ ...
    elem(:,[1 2]);
    elem(:,[2 3]);
    elem(:,[3 1])],2);

[uniqueEdges,~,ic]=unique(edges,'rows');

count=accumarray(ic,1);

bndEdges=uniqueEdges(count==1,:);

bnd=unique(bndEdges(:));

end

%% =====================================================================

function [area,gradX,gradY,hK]=allElementGeometry(node,elem)

P1=node(elem(:,1),:);
P2=node(elem(:,2),:);
P3=node(elem(:,3),:);

detJ=(P2(:,1)-P1(:,1)).*(P3(:,2)-P1(:,2)) - ...
     (P3(:,1)-P1(:,1)).*(P2(:,2)-P1(:,2));

area=0.5*abs(detJ);

if any(area<=1e-15)
    error('Degenerate triangle detected.');
end

gradX=[ ...
    (P2(:,2)-P3(:,2))./detJ,...
    (P3(:,2)-P1(:,2))./detJ,...
    (P1(:,2)-P2(:,2))./detJ];

gradY=[ ...
    (P3(:,1)-P2(:,1))./detJ,...
    (P1(:,1)-P3(:,1))./detJ,...
    (P2(:,1)-P1(:,1))./detJ];

L12=sqrt(sum((P2-P1).^2,2));
L23=sqrt(sum((P3-P2).^2,2));
L31=sqrt(sum((P1-P3).^2,2));

hK=max([L12,L23,L31],[],2);

end

%% =====================================================================
