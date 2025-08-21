function compare_strang_paradiag
%% ===============================================================
%  k-Wave (reference)  vs  EI-Strang (k-space + ParaDiag)
%% ===============================================================
clear; clc; close all;

%% ---------------- User options ----------------
Nx = 128;  Ny = 128;
dx = 0.01; dy = 0.01;

c0   = 1500;     % m/s
rho0 = 1000;     % kg/m^3

t_end = 0.3e-3;  

% k-Wave PML
PML_size_k  = 20;
PML_alpha_k = 2;

% EI PML (Strang)
PML_size_ei  = 20;
PML_alpha_ei = 4;

use_stagger   = true;   % spatial staggering phase shifts
remove_dc     = true;   % remove mean of initial pressure
use_paradiag  = true;   % true: ParaDiag；false
gmres_tol     = 1e-8;
gmres_restart = 50;
gmres_maxit   = 200;

store_mode = "store";   % "store" or "seq"
dtype = 'single';       

%% —— Debug: no PML + short duration (only check spatial discretization/staggering correctness) ——
DEBUG_SHORT_RUN = false;     

if DEBUG_SHORT_RUN
    t_end = 1.0e-4;         

    PML_size_ei  = 0;
    PML_alpha_ei = 0;

    PML_size_k   = 2;
    PML_alpha_k  = 0;

    use_paradiag = false;
end


%% ---------------- Grid & time ----------------
kgrid = kWaveGrid(Nx, dx, Ny, dy);
kgrid.makeTime(c0, [], t_end);
dt      = kgrid.dt;
Nt      = numel(kgrid.t_array);
t_array = kgrid.t_array;
fprintf('Grid %dx%d, dt = %.3g us, Nt = %d\n',Nx,Ny,dt*1e6,Nt);

[xg, yg] = ndgrid(kgrid.x_vec, kgrid.y_vec);

%% ---------------- Initial condition ----------------
sigma0 = 0.08;
p0 = exp(-((xg-mean(kgrid.x_vec)).^2 + (yg-mean(kgrid.y_vec)).^2)/(2*sigma0^2));
if remove_dc, p0 = p0 - mean(p0(:)); end

kx_c = (2*pi/dx)*((-floor(Nx/2)):(ceil(Nx/2)-1))/Nx;
ky_c = (2*pi/dy)*((-floor(Ny/2)):(ceil(Ny/2)-1))/Ny;
[KXc, KYc] = ndgrid(kx_c, ky_c);
KR = sqrt(KXc.^2 + KYc.^2);

kmax = min(pi/dx, pi/dy);   
kc   = 0.60*kmax;           
ks   = 0.80*kmax;           
W = ones(Nx,Ny);
W(KR>=ks) = 0;
mask = (KR>kc & KR<ks);
W(mask) = 0.5*(1 + cos(pi*(KR(mask)-kc)/(ks-kc)));   % raised-cosine 过渡窗

P0k   = fftshift(fft2(p0));
p0_ei = real(ifft2(ifftshift(P0k .* W)));

%% ===============================================================
%% Part A) k-Wave reference
%% ===============================================================
medium.sound_speed = c0;
medium.density     = rho0;
source.p0          = p0;
sensor.mask        = true(Nx,Ny);
sensor.record      = {'p','u'};
input_args = {'PMLSize',PML_size_k,'PMLAlpha',PML_alpha_k, ...
              'PlotPML',false,'DataCast','single'};

disp('Running k-Wave reference ...');
sensor_data = kspaceFirstOrder2D(kgrid, medium, source, sensor, input_args{:});
p_kw  = reshape(sensor_data.p , [Nx,Ny,Nt]);
ux_kw = reshape(sensor_data.ux, [Nx,Ny,Nt]);
uy_kw = reshape(sensor_data.uy, [Nx,Ny,Nt]);

%% ===============================================================
%% Part B) EI-Strang + k-space (+ ParaDiag)
%% ===============================================================
% ---- B1: PML profiles (physical-domain multipliers) ----
ux0    = zeros(Nx,Ny);
uy0    = zeros(Nx,Ny);
rho_x0 = p0_ei/(2*c0^2);
rho_y0 = p0_ei/(2*c0^2);

sx = zeros(Nx,1); sy = zeros(Ny,1);
for i=1:PML_size_ei
    val = PML_alpha_ei*((PML_size_ei - i + 1)/PML_size_ei)^2;
    sx(i)=val; sx(end-i+1)=val;
    sy(i)=val; sy(end-i+1)=val;
end
[SigmaY, SigmaX] = meshgrid(sy, sx);     % Nx×Ny (double)
Sux  = exp(-SigmaX*dt/2);
Suy  = exp(-SigmaY*dt/2);
Srhx = exp(-SigmaX*dt/2);
Srhy = exp(-SigmaY*dt/2);

% Scalar averages
sux_bar  = mean(Sux(:));
suy_bar  = mean(Suy(:));
srhx_bar = mean(Srhx(:));
srhy_bar = mean(Srhy(:));


% ---- B2: centered spectral grids & staggering phases ----
kx_c = (2*pi/dx)*((-floor(Nx/2)):(ceil(Nx/2)-1))/Nx;
ky_c = (2*pi/dy)*((-floor(Ny/2)):(ceil(Ny/2)-1))/Ny;
[KXc, KYc] = ndgrid(kx_c, ky_c);
if use_stagger
    Sxp = exp( 1i*KXc*(dx/2));  Sxm = exp(-1i*KXc*(dx/2));
    Syp = exp( 1i*KYc*(dy/2));  Sym = exp(-1i*KYc*(dy/2));
else
    Sxp = ones(Nx,Ny); Sxm = Sxp; Syp = Sxp; Sym = Sxp;
end
Dx_p2u = 1i*KXc .* Sxp;   Dy_p2u = 1i*KYc .* Syp;   
Dx_u2r = 1i*KXc .* Sxm;   Dy_u2r = 1i*KYc .* Sym;   

% —— Self-check2: staggering consistency
errX = max(abs(Dx_u2r(:) + conj(Dx_p2u(:))));
errY = max(abs(Dy_u2r(:) + conj(Dy_p2u(:))));
fprintf('[stagger] should-be-zero: errX=%.2e, errY=%.2e\n', errX, errY);

% ---- B3: build K0(k) = exp(L*dt), L only (no sigma) ----
K0_all = zeros(4,4,Nx,Ny);    % double
for ix=1:Nx
  for iy=1:Ny
    A0 = [  0,  0, -(c0^2/rho0)*Dx_p2u(ix,iy), -(c0^2/rho0)*Dx_p2u(ix,iy);  % ρx/ρy → ux (∂/∂x)
            0,  0, -(c0^2/rho0)*Dy_p2u(ix,iy), -(c0^2/rho0)*Dy_p2u(ix,iy);  % ρx/ρy → uy (∂/∂y)
         -rho0*Dx_u2r(ix,iy), 0, 0, 0;                                      % ux → ρx
            0,-rho0*Dy_u2r(ix,iy), 0, 0 ];
      K0_all(:,:,ix,iy) = expm(A0*dt);
  end
end

% ---- B4: Run ----
p_ei  = zeros(Nx,Ny,Nt, dtype);
ux_ei = zeros(Nx,Ny,Nt, dtype);
uy_ei = zeros(Nx,Ny,Nt, dtype);

if ~use_paradiag
    % U_{n+1} = 𝓚 U_n
    U = pack4(ux0,uy0,rho_x0,rho_y0, Nx,Ny);   % double
    for n=1:Nt
        [uxs,uys,rhxs,rhys] = unpack4(U, Nx,Ny);
        ux_ei(:,:,n) = cast(real(uxs), dtype);
        uy_ei(:,:,n) = cast(real(uys), dtype);
        p_ei(:,:,n)  = cast(real(c0^2*(rhxs+rhys)), dtype);
        if n<Nt
            U = K_apply_vec(U, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy);
        end
    end
else
    % ParaDiag
    % ======= ParaDiag (ε-circulant) + self check =======
    VERBOSE_PD       = false;   % per-frequency true residual/alpha logging
    DO_SELF_CHECK_PD = true;    % consistency self-check
    USE_PARFOR       = true;    % parfor/for 
    gmres_tol_local  = gmres_tol;
    
    % —— Frequency blocks and ε-circulant radius ——
    L     = 2*Nt - 1;
    omega = 2*pi*(0:L-1)/L;
    tau   = 20;                 
    rho   = exp(-tau / L);      
    
    U0   = pack4(ux0,uy0,rho_x0,rho_y0, Nx,Ny);
    bvec = K_apply_vec(U0, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy);
    
    % —— Preconditioner: 'average half-step damping' (scalar approximation of E) ——
    sux_bar  = mean(Sux(:));  suy_bar  = mean(Suy(:));
    srhx_bar = mean(Srhx(:)); srhy_bar = mean(Srhy(:));
    
    % —— Frequency-domain solve — adapt alpha only for ℓ=1, others alpha=0
    alpha_list_dc = [1e-8,3e-8,1e-7,3e-7,1e-6,3e-6,1e-5,3e-5,1e-4];
    
    Uhat        = complex(zeros(4*Nx*Ny, L));
    alpha_used  = zeros(1,L);
    true_reslog = zeros(1,L);
    
    if USE_PARFOR
        parfor ell = 1:L
            w = rho * exp(1i*omega(ell));          
            if abs(omega(ell)) < 1e-14
                alpha_list = alpha_list_dc;       
            else
                alpha_list = 0;
            end
    
            u_best = []; r_best = Inf; a_best = 0;
            for alpha = alpha_list
                Afun = @(v) v - w * K_apply_vec(v, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy) + alpha*v;
                Mfun = @(v) M1_apply_vec_alpha(v, w, alpha, Nx,Ny, K0_all, sux_bar, suy_bar, srhx_bar, srhy_bar);
                [u_try,flag,relres,iter] = gmres(Afun, bvec, gmres_restart, gmres_tol_local, gmres_maxit, [], Mfun);
                r_true = norm(Afun(u_try) - bvec) / max(1e-14, norm(bvec));
                if r_true < r_best, r_best = r_true; u_best = u_try; a_best = alpha; end
                if r_true <= 10*gmres_tol_local, break; end
            end
    
            if VERBOSE_PD
                fprintf('ell=%4d | alpha=%-8.1e  true-res=%.2e  (tol=%g)\n', ell, a_best, r_best, gmres_tol_local);
            end
            Uhat(:,ell)       = u_best;
            alpha_used(ell)   = a_best;
            true_reslog(ell)  = r_best;
        end
    else
        for ell = 1:L
            w = rho * exp(1i*omega(ell));
            if abs(omega(ell)) < 1e-14
                alpha_list = alpha_list_dc;
            else
                alpha_list = 0;
            end
    
            u_best = []; r_best = Inf; a_best = 0;
            for alpha = alpha_list
                Afun = @(v) v - w * K_apply_vec(v, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy) + alpha*v;
                Mfun = @(v) M1_apply_vec_alpha(v, w, alpha, Nx,Ny, K0_all, sux_bar, suy_bar, srhx_bar, srhy_bar);
                [u_try,flag,relres,iter] = gmres(Afun, bvec, gmres_restart, gmres_tol_local, gmres_maxit, [], Mfun);
                r_true = norm(Afun(u_try) - bvec) / max(1e-14, norm(bvec));
                if r_true < r_best, r_best = r_true; u_best = u_try; a_best = alpha; end
                if r_true <= 10*gmres_tol_local, break; end
            end
    
            if VERBOSE_PD
                fprintf('ell=%4d | alpha=%-8.1e  true-res=%.2e  (tol=%g)\n', ell, a_best, r_best, gmres_tol_local);
            end
            Uhat(:,ell)       = u_best;
            alpha_used(ell)   = a_best;
            true_reslog(ell)  = r_best;
        end
    end
    
    % —— Time reconstruction  ——
    % U^n ≈ (1/L) * sum_ell  Uhat(:,ell) * w_ell^{-(n-1)},  w_ell = rho*e^{i*omega(ell)}
    Upad_fft = fft(Uhat, L, 2);          
    rho_pow  = rho .^ (0:Nt-1);          
    Useq     = Upad_fft(:,1:Nt) ./ (L * rho_pow);   

    scale = norm(Useq(:,1)) / max(1e-14, norm(K_apply_vec(U0, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy)));
    fprintf('scale ≈ %.3f (target ≈ 1)\n', scale);
    
    % —— Write back physical fields ——
    for n=1:Nt
        [uxs,uys,rhxs,rhys] = unpack4(Useq(:,n), Nx,Ny);
        ux_ei(:,:,n) = cast(real(uxs), dtype);
        uy_ei(:,:,n) = cast(real(uys), dtype);
        p_ei(:,:,n)  = cast(real(c0^2*(rhxs+rhys)), dtype);
    end
    
    % ======= Consistency self-check (can be turned off) =======
    if DO_SELF_CHECK_PD
        % Frequency-domain residual probe
        KU0 = K_apply_vec(U0, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy);
        max_resA = 0; ellA = 0;
        for ell = 1:L
            w     = rho * exp(1i*omega(ell));        
            alpha = alpha_used(ell);
            uhat  = Uhat(:,ell);
            rA = norm( uhat - w*K_apply_vec(uhat, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy) + alpha*uhat - KU0 ) ...
               / max(1e-14, norm(KU0));
            if rA > max_resA, max_resA = rA; ellA = ell; end
        end
        fprintf('[RES-PROBE] max rA=%.2e at ell=%d\n', max_resA, ellA);
    
        % Step-1 ：U^1_PD = K*U^0
        U1_seq = KU0;         % K*U0
        U1_pd  = Useq(:,1);   % ParaDiag reconstruction at step 1
        r1  = norm(U1_pd - U1_seq)/max(1e-14, norm(U1_seq));
        rU0 = norm(U1_pd - U0)    /max(1e-14, norm(U0));
        fprintf('[STEP1] ‖U1_pd-KU0‖/‖KU0‖=%.2e, ‖U1_pd-U0‖/‖U0‖=%.2e\n', r1, rU0);
    
        Nt_chk = min(Nt, 10);
        U_seq  = U0;  max_rel = 0;  n_at = 0;
        for n = 1:Nt_chk
            U_seq = K_apply_vec(U_seq, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy);  
            rel = norm(Useq(:,n) - U_seq) / max(1e-14, norm(U_seq));
            if rel > max_rel, max_rel = rel; n_at = n; end
        end
        fprintf('[SELF-CHECK] PD vs seq-EI: Nt_chk=%d, max rel err=%.2e at step n=%d (gmres tol=%g)\n',...
                Nt_chk, max_rel, n_at, gmres_tol_local);
    end
    % ======= end ParaDiag + self-check =======


end


%% ===============================================================
%% Part C) plots & metrics
%% ===============================================================
[~, npick] = min(abs(t_array - 0.30e-3));

figure('Position',[60 60 1200 520],'Color','w');
sgtitle(sprintf('Snapshots at t=%.2f ms', t_array(npick)*1e3),'FontSize',14);
subplot(2,3,1); imagesc(kgrid.x_vec,kgrid.y_vec, p_kw(:,:,npick)'); axis image; set(gca,'YDir','normal'); title('k-Wave p'); colorbar;
subplot(2,3,2); imagesc(kgrid.x_vec,kgrid.y_vec, p_ei(:,:,npick)'); axis image; set(gca,'YDir','normal'); title('EI-Strang p'); colorbar;
subplot(2,3,3); imagesc(kgrid.x_vec,kgrid.y_vec, (double(p_ei(:,:,npick))-double(p_kw(:,:,npick)))'); axis image; set(gca,'YDir','normal'); title('diff p'); colorbar;
subplot(2,3,4); imagesc(kgrid.x_vec,kgrid.y_vec, ux_kw(:,:,npick)'); axis image; set(gca,'YDir','normal'); title('k-Wave u_x'); colorbar;
subplot(2,3,5); imagesc(kgrid.x_vec,kgrid.y_vec, ux_ei(:,:,npick)'); axis image; set(gca,'YDir','normal'); title('EI-Strang u_x'); colorbar;
subplot(2,3,6); imagesc(kgrid.x_vec,kgrid.y_vec, (double(ux_ei(:,:,npick))-double(ux_kw(:,:,npick)))'); axis image; set(gca,'YDir','normal'); title('diff u_x'); colorbar;

%% ===== Extra: multiple pressure snapshots (match original colors) =====
snap_times_ms = [0.01,0.05, 0.10, 0.15, 0.20, 0.25];     
snap_times_s  = snap_times_ms * 1e-3;
idx = arrayfun(@(t) find(abs(t_array - t) == min(abs(t_array - t)), 1), snap_times_s);

outdir = "snaps_pressure";
if ~exist(outdir, 'dir'); mkdir(outdir); end

cm_now = colormap;  

for k = 1:numel(idx)
    n   = idx(k);
    tms = t_array(n)*1e3;

    fig = figure('Position',[60 60 900 380],'Color','w');
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');
    colormap(cm_now);   

    nexttile;
    imagesc(kgrid.x_vec, kgrid.y_vec, p_kw(:,:,n)'); axis image; set(gca,'YDir','normal');
    colorbar; title(sprintf('k-Wave p  (t=%.3f ms)', tms));

    nexttile;
    imagesc(kgrid.x_vec, kgrid.y_vec, p_ei(:,:,n)'); axis image; set(gca,'YDir','normal');
    colorbar; title('EI-Strang p');

    exportgraphics(fig, fullfile(outdir, sprintf('snap_p_t%0.3fms.png', tms)), 'Resolution', 200);
end



%% ----- Centerline profiles (pressure) -----
ixc = round(Nx/2);          
iyc = round(Ny/2);          

figure('Position',[80 80 1000 380],'Color','w');
subplot(1,2,1);  % y = mid, plot vs x
plot(kgrid.x_vec, squeeze(double(p_kw(:,iyc,npick))), 'k-', 'LineWidth',1.3); hold on;
plot(kgrid.x_vec, squeeze(double(p_ei(:,iyc,npick))), 'r--', 'LineWidth',1.3);
grid on; xlabel('x (m)'); ylabel('p');
title(sprintf('Centerline (y=%.3f m)  p(x)', kgrid.y_vec(iyc)));
legend('k-Wave','EI-Strang');

subplot(1,2,2);  % x = mid, plot vs y
plot(kgrid.y_vec, squeeze(double(p_kw(ixc,:,npick))), 'k-', 'LineWidth',1.3); hold on;
plot(kgrid.y_vec, squeeze(double(p_ei(ixc,:,npick))), 'r--', 'LineWidth',1.3);
grid on; xlabel('y (m)'); ylabel('p');
title(sprintf('Centerline (x=%.3f m)  p(y)', kgrid.x_vec(ixc)));
legend('k-Wave','EI-Strang');


%% ----- Energy decay & PML reflection -----
% Energy proxy：E ~ ∑ [ p^2/(rho0*c0^2) + rho0*(u_x^2+u_y^2) ] * dx*dy
Ein = zeros(1,Nt); Eei = zeros(1,Nt);
PMask = true(Nx,Ny);
ring = max(PML_size_k, PML_size_ei);  
PMask(1+ring:end-ring, 1+ring:end-ring) = false;   

refl_kw = zeros(1,Nt); refl_ei = zeros(1,Nt);
for n = 1:Nt
    pk  = double(p_kw(:,:,n));         p2k  = pk.^2/(rho0*c0^2);
    uxk = double(ux_kw(:,:,n));        uyk  = double(uy_kw(:,:,n));
    Ekw = p2k + rho0*(uxk.^2 + uyk.^2);
    Ein(n) = sum(Ekw,'all')*dx*dy;
    refl_kw(n) = sum(Ekw(PMask),'all') * dx * dy/ max(1e-16, Ein(n));

    pei  = double(p_ei(:,:,n));        p2e  = pei.^2/(rho0*c0^2);
    uxe  = double(ux_ei(:,:,n));       uye  = double(uy_ei(:,:,n));
    Eei_ = p2e + rho0*(uxe.^2 + uye.^2);
    Eei(n) = sum(Eei_,'all')*dx*dy;
    refl_ei(n) = sum(Eei_(PMask),'all') * dx * dy/ max(1e-16, Eei(n));
end

figure('Position',[90 90 920 420],'Color','w');
subplot(1,2,1);
plot(t_array*1e3, Ein, '-k','LineWidth',1.2); hold on;
plot(t_array*1e3, Eei, '--r','LineWidth',1.2);
grid on; xlabel('time (ms)'); ylabel('Energy proxy');
legend('k-Wave','EI-Strang'); title('Energy decay');

subplot(1,2,2);
plot(t_array*1e3, refl_kw, '-k','LineWidth',1.2); hold on;
plot(t_array*1e3, refl_ei, '--r','LineWidth',1.2);
grid on; xlabel('time (ms)'); ylabel('Energy in PML / total');
legend('k-Wave','EI-Strang'); title('PML reflection ratio');

%% ===== Animated movie: pressure (k-Wave vs EI-Strang) — parula + auto scaling =====
fps    = 20;
stride = max(1, floor(Nt/300));   
gif_fn = 'pressure_compare.gif';
mp4_fn = 'pressure_compare.mp4';

fig = figure('Color','w','Position',[60 60 1200 450]);

ax1 = subplot(1,3,1);
hk = imagesc(kgrid.x_vec, kgrid.y_vec, p_kw(:,:,1)'); 
axis image; set(gca,'YDir','normal'); title('k-Wave p'); colorbar;

ax2 = subplot(1,3,2);
he = imagesc(kgrid.x_vec, kgrid.y_vec, p_ei(:,:,1)');
axis image; set(gca,'YDir','normal'); title('EI-Strang p'); colorbar;

ax3 = subplot(1,3,3);
hd = imagesc(kgrid.x_vec, kgrid.y_vec, (double(p_ei(:,:,1)) - double(p_kw(:,:,1)))');
axis image; set(gca,'YDir','normal'); title('diff p (EI - k-Wave)'); colorbar;

colormap(fig, parula);   
tlabel = sgtitle(sprintf('t = %.2f ms', 1e3*t_array(1)), 'FontSize', 14);

v = VideoWriter(mp4_fn, 'MPEG-4'); v.FrameRate = fps; open(v);

for n = 1:stride:Nt
    set(hk, 'CData', p_kw(:,:,n)');
    set(he, 'CData', p_ei(:,:,n)');
    set(hd, 'CData', (double(p_ei(:,:,n)) - double(p_kw(:,:,n)))');
    set(tlabel, 'String', sprintf('t = %.2f ms', 1e3*t_array(n)));

    caxis(ax1, 'auto'); 
    caxis(ax2, 'auto'); 
    caxis(ax3, 'auto');

    drawnow;

    frame = getframe(fig);
    im = frame2im(frame);
    [A,map] = rgb2ind(im, 256);
    if n == 1
        imwrite(A, map, gif_fn, 'gif', 'LoopCount', Inf, 'DelayTime', 1/fps);
    else
        imwrite(A, map, gif_fn, 'gif', 'WriteMode', 'append', 'DelayTime', 1/fps);
    end
    writeVideo(v, frame);
end
close(v);
disp(['Saved: ', gif_fn, '  &  ', mp4_fn]);



end % ======= end of main =======

%% ───────────────────── helper subfunctions ─────────────────────

function y = K_apply_vec(v, Nx,Ny, K0_all, Sux,Suy,Srhx,Srhy)
% One Strang step:  y = e^{dt/2 S}  F^{-1} K0 F  e^{dt/2 S} v
[ux,uy,rhx,rhy] = unpack4(v, Nx,Ny);

% physical half step
ux  = Sux .* ux;   uy  = Suy .* uy;
rhx = Srhx.* rhx;  rhy = Srhy.* rhy;

% to k-space
UX = fftshift(fft2(ux));  UY = fftshift(fft2(uy));
RX = fftshift(fft2(rhx)); RY = fftshift(fft2(rhy));

% per-mode 4x4 multiply
for ix=1:Nx
  for iy=1:Ny
    Uloc = [UX(ix,iy); UY(ix,iy); RX(ix,iy); RY(ix,iy)];
    Uloc = K0_all(:,:,ix,iy) * Uloc;
    UX(ix,iy)=Uloc(1); UY(ix,iy)=Uloc(2);
    RX(ix,iy)=Uloc(3); RY(ix,iy)=Uloc(4);
  end
end

% back to physical
ux  = ifft2(ifftshift(UX));  
uy  = ifft2(ifftshift(UY));
rhx = ifft2(ifftshift(RX));
rhy = ifft2(ifftshift(RY));

% physical half step
ux  = Sux .* ux;   uy  = Suy .* uy;
rhx = Srhx.* rhx;  rhy = Srhy.* rhy;

y = pack4(ux,uy,rhx,rhy, Nx,Ny);  % column vector (double)
end

function v = pack4(ux,uy,rhx,rhy, Nx,Ny)
v = [ux(:); uy(:); rhx(:); rhy(:)];
end

function [ux,uy,rhx,rhy] = unpack4(v, Nx,Ny)
ux  = reshape(v(              1 :   Nx*Ny         ), Nx,Ny);
uy  = reshape(v(   Nx*Ny +    1 : 2*Nx*Ny         ), Nx,Ny);
rhx = reshape(v( 2*Nx*Ny +    1 : 3*Nx*Ny         ), Nx,Ny);
rhy = reshape(v( 3*Nx*Ny +    1 : 4*Nx*Ny         ), Nx,Ny);
end

function y = M1_apply_vec_alpha(v, w, alpha, Nx,Ny, K0_all, sux_bar, suy_bar, srhx_bar, srhy_bar)
    [ux,uy,rhx,rhy] = unpack4(v, Nx,Ny);

    % Average half-step damping
    ux  = sux_bar  * ux;   uy  = suy_bar  * uy;
    rhx = srhx_bar * rhx;  rhy = srhy_bar * rhy;

    UX = fftshift(fft2(ux));  UY = fftshift(fft2(uy));
    RX = fftshift(fft2(rhx)); RY = fftshift(fft2(rhy));

    %  [(1+alpha)I - w K0] * Yhat = Vhat
    for ix=1:Nx
      for iy=1:Ny
        Vhat = [UX(ix,iy); UY(ix,iy); RX(ix,iy); RY(ix,iy)];
        Mloc = (1+alpha)*eye(4) - w * K0_all(:,:,ix,iy);
        if rcond(Mloc) < 1e-8
            Yloc = pinv(Mloc, 1e-6) * Vhat;
        else
            Yloc = Mloc \ Vhat;
        end
        UX(ix,iy)=Yloc(1); UY(ix,iy)=Yloc(2);
        RX(ix,iy)=Yloc(3); RY(ix,iy)=Yloc(4);
      end
    end

    ux  = ifft2(ifftshift(UX));
    uy  = ifft2(ifftshift(UY));
    rhx = ifft2(ifftshift(RX));
    rhy = ifft2(ifftshift(RY));

    % Average half-step damping (approximate right E)
    ux  = sux_bar  * ux;   uy  = suy_bar  * uy;
    rhx = srhx_bar * rhx;  rhy = srhy_bar * rhy;

    y = pack4(ux,uy,rhx,rhy, Nx,Ny);
end



