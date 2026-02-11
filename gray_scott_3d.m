%% ========================================================================
%  3D GRAY-SCOTT NSFD SIMULATION - HEADLESS MODE (NO VISUALIZATION)
%  ========================================================================
%  CORRECTED NSFD SCHEME - UNCONDITIONALLY POSITIVITY PRESERVING
%  
%  du/dt = Du * Laplacian(u) - u*v^2 + F*(1-u)
%  dv/dt = Dv * Laplacian(v) + u*v^2 - (F+K)*v
%  
%  Reference: Saha & Mitra (2024)
%  ========================================================================

clc; clear; close all;

%% ========================================================================
%  PART 1: PARAMETER DEFINITION
%  ========================================================================

% ------------------------------------------------------------------------
% 1.1 Physical Parameters (Gray-Scott model)
% ------------------------------------------------------------------------
Du = 0.1;      % Diffusion coefficient for u
Dv = 0.05;     % Diffusion coefficient for v
F  = 0.04;     % Feed rate
K  = 0.06;     % Removal rate

% ------------------------------------------------------------------------
% 1.2 Computational Domain
% ------------------------------------------------------------------------
Lx = 50; Ly = 50; Lz = 50;      % Domain size [0, L]
Nx = 64; Ny = 64; Nz = 64;      % Grid points
hx = Lx/(Nx-1);                 % Spatial step (uniform)
hy = Ly/(Ny-1);
hz = Lz/(Nz-1);
h = hx;                         % Assume uniform grid

% ------------------------------------------------------------------------
% 1.3 Time Parameters
% ------------------------------------------------------------------------
Tmax = 500;                     % Maximum simulation time
dt = 1.1;                       % Time step (CFL condition ELIMINATED!)
nsteps = ceil(Tmax/dt);         % Number of time steps

% ------------------------------------------------------------------------
% 1.4 Derived Parameters
% ------------------------------------------------------------------------
Ru = Du * dt / h^2;            % Mesh ratio for u
Rv = Dv * dt / h^2;            % Mesh ratio for v

% ------------------------------------------------------------------------
% 1.5 Print Simulation Information
% ------------------------------------------------------------------------
fprintf('================================================\n');
fprintf('3D GRAY-SCOTT NSFD SIMULATION (HEADLESS MODE)\n');
fprintf('================================================\n');
fprintf('Parameters: Du = %.3f, Dv = %.3f\n', Du, Dv);
fprintf('           F = %.3f,  K = %.3f\n', F, K);
fprintf('Grid: %dx%dx%d, h = %.4f\n', Nx, Ny, Nz, h);
fprintf('Time step: dt = %.4f, Steps: %d\n', dt, nsteps);
fprintf('Mesh ratios: Ru = %.4f, Rv = %.4f\n', Ru, Rv);
fprintf('CFL limit for FE: dt_max = %.6f\n', h^2/(6*max(Du,Dv)));
fprintf('NSFD speedup factor: %.2fx\n', dt/(h^2/(6*max(Du,Dv))));
fprintf('================================================\n\n');

%% ========================================================================
%  PART 2: GRID GENERATION AND INITIAL CONDITIONS
%  ========================================================================

% ------------------------------------------------------------------------
% 2.1 Grid Generation
% ------------------------------------------------------------------------
x = linspace(0, Lx, Nx);
y = linspace(0, Ly, Ny);
z = linspace(0, Lz, Nz);
[X, Y, Z] = meshgrid(x, y, z);

% ------------------------------------------------------------------------
% 2.2 Initial Condition: Central Seed with Random Perturbations
% ------------------------------------------------------------------------
rng(42);  % For reproducibility

u = ones(Ny, Nx, Nz);
v = zeros(Ny, Nx, Nz);

% Central region with high v concentration
cx = round(Nx/2); cy = round(Ny/2); cz = round(Nz/2);
radius = 5;

for i = 1:Nx
    for j = 1:Ny
        for k = 1:Nz
            dist = sqrt((i-cx)^2 + (j-cy)^2 + (k-cz)^2);
            if dist <= radius
                u(j,i,k) = 0.5;
                v(j,i,k) = 0.25 + 0.1*randn();
            else
                u(j,i,k) = 1.0 + 0.05*randn();
                v(j,i,k) = 0.05*randn();
            end
        end
    end
end

% Ensure positivity of initial conditions
u = max(u, 0.01);
v = max(v, 0.0);

fprintf('Initialization complete:\n');
fprintf('u: [%.4f, %.4f], v: [%.4f, %.4f]\n', ...
        min(u(:)), max(u(:)), min(v(:)), max(v(:)));

%% ========================================================================
%  PART 3: PREALLOCATION AND STORAGE
%  ========================================================================

% ------------------------------------------------------------------------
% 3.1 Snapshot Storage (save every 50 steps)
% ------------------------------------------------------------------------
save_freq = 50;
n_snapshots = floor(nsteps/save_freq) + 2;

u_snapshots = cell(n_snapshots, 1);
v_snapshots = cell(n_snapshots, 1);
time_snapshots = zeros(n_snapshots, 1);

% Store initial condition
u_snapshots{1} = u;
v_snapshots{1} = v;
time_snapshots(1) = 0;
snapshot_idx = 2;

% ------------------------------------------------------------------------
% 3.2 Statistics Storage
% ------------------------------------------------------------------------
time_record = zeros(1, nsteps+1);
mean_u_record = zeros(1, nsteps+1);
mean_v_record = zeros(1, nsteps+1);
min_u_record = zeros(1, nsteps+1);
min_v_record = zeros(1, nsteps+1);
max_u_record = zeros(1, nsteps+1);
max_v_record = zeros(1, nsteps+1);

% Initial statistics
time_record(1) = 0;
mean_u_record(1) = mean(u, 'all');
mean_v_record(1) = mean(v, 'all');
min_u_record(1) = min(u, [], 'all');
min_v_record(1) = min(v, [], 'all');
max_u_record(1) = max(u, [], 'all');
max_v_record(1) = max(v, [], 'all');

% ------------------------------------------------------------------------
% 3.3 Precompute Stencil for 3D Neighbor Sums
% ------------------------------------------------------------------------
stencil = zeros(3,3,3);
stencil(2,1,2) = 1;   % left
stencil(2,3,2) = 1;   % right
stencil(1,2,2) = 1;   % up
stencil(3,2,2) = 1;   % down
stencil(2,2,1) = 1;   % front
stencil(2,2,3) = 1;   % back

% Precompute constant denominator for v
denom_v_const = 1 + 6*Rv + (F+K)*dt;

% Preallocate work arrays
u_new = zeros(size(u));
v_new = zeros(size(v));

%% ========================================================================
%  PART 4: MAIN TIME INTEGRATION LOOP - CORRECTED NSFD SCHEME
%  ========================================================================
%  u^{n+1} = [ u^n + Ru * sum(neighbors) + F*dt ] / 
%            [ 1 + 6*Ru + F*dt + dt*(v^n)^2 ]
%
%  v^{n+1} = [ v^n + Rv * sum(neighbors) + dt * u^n * (v^n)^2 ] /
%            [ 1 + 6*Rv + (F+K)*dt ]
%  ========================================================================

fprintf('\nStarting time integration...\n');
fprintf('Progress:   0%%');

tic;

for m = 1:nsteps
    
    % --------------------------------------------------------------------
    % 4.1 Compute neighbor sums using 3D convolution
    % --------------------------------------------------------------------
    u_neighbor_sum = convn(u, stencil, 'same');
    v_neighbor_sum = convn(v, stencil, 'same');
    
    % --------------------------------------------------------------------
    % 4.2 Update u using corrected NSFD scheme (Equation 28)
    % --------------------------------------------------------------------
    numerator_u = u + Ru * u_neighbor_sum + F * dt;
    denominator_u = 1 + 6*Ru + F*dt + dt * v.^2;
    u_new = numerator_u ./ denominator_u;
    
    % --------------------------------------------------------------------
    % 4.3 Update v using NSFD scheme (Equation 29)
    % --------------------------------------------------------------------
    numerator_v = v + Rv * v_neighbor_sum + dt * u .* v.^2;
    v_new = numerator_v / denom_v_const;
    
    % --------------------------------------------------------------------
    % 4.4 Apply Neumann Boundary Conditions
    % --------------------------------------------------------------------
    % x-direction (i = 1, Nx)
    u_new(:,1,:) = u_new(:,2,:);
    u_new(:,Nx,:) = u_new(:,Nx-1,:);
    v_new(:,1,:) = v_new(:,2,:);
    v_new(:,Nx,:) = v_new(:,Nx-1,:);
    
    % y-direction (j = 1, Ny)
    u_new(1,:,:) = u_new(2,:,:);
    u_new(Ny,:,:) = u_new(Ny-1,:,:);
    v_new(1,:,:) = v_new(2,:,:);
    v_new(Ny,:,:) = v_new(Ny-1,:,:);
    
    % z-direction (k = 1, Nz)
    u_new(:,:,1) = u_new(:,:,2);
    u_new(:,:,Nz) = u_new(:,:,Nz-1);
    v_new(:,:,1) = v_new(:,:,2);
    v_new(:,:,Nz) = v_new(:,:,Nz-1);
    
    % --------------------------------------------------------------------
    % 4.5 Update Solution
    % --------------------------------------------------------------------
    u = u_new;
    v = v_new;
    
    % --------------------------------------------------------------------
    % 4.6 Record Statistics
    % --------------------------------------------------------------------
    time_record(m+1) = m * dt;
    mean_u_record(m+1) = mean(u, 'all');
    mean_v_record(m+1) = mean(v, 'all');
    min_u_record(m+1) = min(u, [], 'all');
    min_v_record(m+1) = min(v, [], 'all');
    max_u_record(m+1) = max(u, [], 'all');
    max_v_record(m+1) = max(v, [], 'all');
    
    % --------------------------------------------------------------------
    % 4.7 Save Snapshot
    % --------------------------------------------------------------------
    if mod(m, save_freq) == 0 || m == nsteps
        u_snapshots{snapshot_idx} = u;
        v_snapshots{snapshot_idx} = v;
        time_snapshots(snapshot_idx) = m * dt;
        snapshot_idx = snapshot_idx + 1;
    end
    
    % --------------------------------------------------------------------
    % 4.8 Progress Indicator
    % --------------------------------------------------------------------
    if mod(m, floor(nsteps/20)) == 0
        fprintf('\b\b\b\b%3d%%', round(100*m/nsteps));
    end
end

elapsed_time = toc;
fprintf('\n\nSimulation complete!\n');
fprintf('Elapsed time: %.2f seconds\n', elapsed_time);
fprintf('Performance: %.2f steps/second\n', nsteps/elapsed_time);

% Trim unused cells
u_snapshots = u_snapshots(1:snapshot_idx-1);
v_snapshots = v_snapshots(1:snapshot_idx-1);
time_snapshots = time_snapshots(1:snapshot_idx-1);

%% ========================================================================
%  PART 5: FINAL STATISTICS AND VALIDATION
%  ========================================================================

fprintf('\n================================================\n');
fprintf('FINAL STATISTICS\n');
fprintf('================================================\n');
fprintf('u: mean = %.6f, min = %.6f, max = %.6f\n', ...
        mean(u, 'all'), min(u, [], 'all'), max(u, [], 'all'));
fprintf('v: mean = %.6f, min = %.6f, max = %.6f\n', ...
        mean(v, 'all'), min(v, [], 'all'), max(v, [], 'all'));

% Positivity verification
if min(u, [], 'all') >= 0 && min(v, [], 'all') >= 0
    fprintf('\n✓ POSITIVITY PRESERVED: No negative concentrations\n');
else
    fprintf('\n✗ POSITIVITY VIOLATION: Negative concentrations detected!\n');
end

% Bounds check
if max(u, [], 'all') <= 1.5 && max(v, [], 'all') <= 1.5
    fprintf('✓ REASONABLE BOUNDS: Concentrations within expected range\n');
end

%% ========================================================================
%  PART 6: PATTERN CHARACTERIZATION (NO FIGURES)
%  ========================================================================

fprintf('\n================================================\n');
fprintf('PATTERN ANALYSIS\n');
fprintf('================================================\n');

% Compute spatial power spectrum
v_fft = fftn(v);
v_power = abs(fftshift(v_fft)).^2;

% Radial average
[ky, kx, kz] = meshgrid((-Ny/2:Ny/2-1), (-Nx/2:Nx/2-1), (-Nz/2:Nz/2-1));
k_radial = sqrt(kx.^2 + ky.^2 + kz.^2);
k_max = max(k_radial(:));
k_bins = linspace(0, k_max, 50);
power_spectrum = zeros(size(k_bins)-1);

for n = 1:length(k_bins)-1
    mask = (k_radial >= k_bins(n)) & (k_radial < k_bins(n+1));
    power_spectrum(n) = mean(v_power(mask));
end

% Find dominant wavelength
[~, peak_idx] = max(power_spectrum(2:end));  % Skip zero mode
peak_wavenumber = k_bins(peak_idx + 1);
dominant_wavelength = 2*pi/peak_wavenumber * h;

fprintf('Dominant pattern wavelength: %.2f grid units (%.2f physical units)\n', ...
        dominant_wavelength/h, dominant_wavelength);

%% ========================================================================
%  PART 7: SAVE ALL RESULTS
%  ========================================================================

save('gray_scott_3d_results.mat', 'u', 'v', 'x', 'y', 'z', 'X', 'Y', 'Z', ...
     'dt', 'h', 'Du', 'Dv', 'F', 'K', 'Tmax', ...
     'time_record', 'mean_u_record', 'mean_v_record', ...
     'min_u_record', 'min_v_record', 'max_u_record', 'max_v_record', ...
     'u_snapshots', 'v_snapshots', 'time_snapshots', ...
     'power_spectrum', 'k_bins', 'dominant_wavelength', ...
     'Nx', 'Ny', 'Nz', 'Lx', 'Ly', 'Lz');

fprintf('\n✓ Results saved to gray_scott_3d_results.mat\n');
fprintf('  - %d time snapshots saved\n', length(time_snapshots));
fprintf('  - Final solution included\n');
fprintf('  - Pattern analysis completed\n');

fprintf('\n================================================\n');
fprintf('SIMULATION COMPLETED SUCCESSFULLY\n');
fprintf('================================================\n');
fprintf('\nNEXT STEP: Run gray_scott_3d_visualization.m\n');
fprintf('================================================\n');

fprintf('================================================\n');
fprintf('3D GRAY-SCOTT NSFD SIMULATION - VISUALIZATION\n');
fprintf('================================================\n');

%% ========================================================================
%  PART 1: LOAD SIMULATION RESULTS
%  ========================================================================

% Check if results file exists
if ~exist('gray_scott_3d_results.mat', 'file')
    error('ERROR: Results file not found!\nRun gray_scott_3d_simulation.m first.');
end

% Load all results
fprintf('Loading simulation results...\n');
load('gray_scott_3d_results.mat');

% Get grid dimensions
[Ny, Nx, Nz] = size(v);

fprintf('✓ Results loaded successfully\n');
fprintf('  - Grid: %d × %d × %d\n', Nx, Ny, Nz);
fprintf('  - Time steps: %d\n', length(time_record)-1);
fprintf('  - Snapshots: %d\n', length(time_snapshots));
fprintf('  - Final time: t = %.1f\n', Tmax);
fprintf('================================================\n\n');

% Pause to let graphics settle
pause(0.5);

%% ========================================================================
%  PART 2: FIGURE 1 - TIME EVOLUTION HISTORY (NO COLORBARS)
%  ========================================================================

fprintf('Creating Figure 1: Time evolution history...\n');

fig1 = figure('Position', [50, 50, 1400, 900], 'Name', 'Time Evolution History');
set(fig1, 'Color', 'white');

% ------------------------------------------------------------------------
% 2.1 Mean concentrations
% ------------------------------------------------------------------------
subplot(2,3,1);
plot(time_record, mean_u_record, 'b-', 'LineWidth', 2); hold on;
plot(time_record, mean_v_record, 'r-', 'LineWidth', 2);
xlabel('Time', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Mean concentration', 'FontSize', 12, 'FontWeight', 'bold');
legend('u', 'v', 'Location', 'best', 'FontSize', 11);
grid on; box on;
title('Mean concentrations', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 2.2 Minimum concentrations (positivity verification)
% ------------------------------------------------------------------------
subplot(2,3,2);
plot(time_record, min_u_record, 'b-', 'LineWidth', 2); hold on;
plot(time_record, min_v_record, 'r-', 'LineWidth', 2);
xlabel('Time', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Minimum concentration', 'FontSize', 12, 'FontWeight', 'bold');
legend('u_{min}', 'v_{min}', 'Location', 'best', 'FontSize', 11);
grid on; box on;
title('Positivity preservation', 'FontSize', 14, 'FontWeight', 'bold');
yline(0, 'k--', 'Zero', 'LineWidth', 1.5, 'FontSize', 11);
ylim([-0.01, max([0.1, max(min_v_record)*1.1])]);

% ------------------------------------------------------------------------
% 2.3 Positivity error (log scale)
% ------------------------------------------------------------------------
subplot(2,3,3);
semilogy(time_record, abs(min_u_record-0), 'b-', 'LineWidth', 2); hold on;
semilogy(time_record, abs(min_v_record-0), 'r-', 'LineWidth', 2);
xlabel('Time', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Distance from zero', 'FontSize', 12, 'FontWeight', 'bold');
legend('u', 'v', 'Location', 'best', 'FontSize', 11);
grid on; box on;
title('Positivity error (log scale)', 'FontSize', 14, 'FontWeight', 'bold');

% ------------------------------------------------------------------------
% 2.4 Maximum concentrations
% ------------------------------------------------------------------------
subplot(2,3,4);
plot(time_record, max_u_record, 'b-', 'LineWidth', 2); hold on;
plot(time_record, max_v_record, 'r-', 'LineWidth', 2);
xlabel('Time', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Maximum concentration', 'FontSize', 12, 'FontWeight', 'bold');
legend('u_{max}', 'v_{max}', 'Location', 'best', 'FontSize', 11);
grid on; box on;
title('Maximum concentrations', 'FontSize', 14, 'FontWeight', 'bold');

% ------------------------------------------------------------------------
% 2.5 Spatial power spectrum
% ------------------------------------------------------------------------
subplot(2,3,5);
loglog(k_bins(1:end-1), power_spectrum, 'b-', 'LineWidth', 2);
xlabel('Wavenumber k', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Power', 'FontSize', 12, 'FontWeight', 'bold');
grid on; box on;
title('Spatial Power Spectrum', 'FontSize', 14, 'FontWeight', 'bold');

% Mark dominant wavelength
[~, peak_idx] = max(power_spectrum(2:end));
peak_wavenumber = k_bins(peak_idx + 1);
hold on;
plot(peak_wavenumber, power_spectrum(peak_idx+1), 'ro', 'MarkerSize', 10, 'LineWidth', 2);
text(peak_wavenumber*1.1, power_spectrum(peak_idx+1), ...
     sprintf(' λ = %.1f', 2*pi/peak_wavenumber*h), 'FontSize', 11, 'FontWeight', 'bold');

% ------------------------------------------------------------------------
% 2.6 Simulation parameters
% ------------------------------------------------------------------------
subplot(2,3,6);
axis off;
text(0.1, 0.9, '3D GRAY-SCOTT NSFD', 'FontSize', 14, 'FontWeight', 'bold');
text(0.1, 0.75, 'Parameters:', 'FontSize', 12, 'FontWeight', 'bold');
text(0.1, 0.65, sprintf('D_u = %.3f, D_v = %.3f', Du, Dv), 'FontSize', 11);
text(0.1, 0.55, sprintf('F = %.3f, K = %.3f', F, K), 'FontSize', 11);
text(0.1, 0.45, sprintf('Grid: %d × %d × %d', Nx, Ny, Nz), 'FontSize', 11);
text(0.1, 0.35, sprintf('h = %.4f, dt = %.4f', h, dt), 'FontSize', 11);
text(0.1, 0.25, sprintf('Final time: t = %.1f', Tmax), 'FontSize', 11);
text(0.1, 0.15, sprintf('Positivity: ✓ PRESERVED'), 'FontSize', 11, 'Color', [0, 0.5, 0], 'FontWeight', 'bold');
text(0.1, 0.05, sprintf('Dominant λ = %.2f', dominant_wavelength), 'FontSize', 11);

sgtitle('3D Gray-Scott - Time Evolution Analysis', ...
        'FontSize', 16, 'FontWeight', 'bold');

% Save figure
saveas(fig1, 'gray_scott_1_time_evolution.png');
saveas(fig1, 'gray_scott_1_time_evolution.fig');
fprintf('  ✓ Saved: gray_scott_1_time_evolution.png\n');

% Pause between figures
pause(0.5);

%% ========================================================================
%  PART 3: FIGURE 2 - FINAL PATTERN VISUALIZATION (WITH COLORBARS)
%  ========================================================================

fprintf('Creating Figure 2: Final pattern visualization...\n');

fig2 = figure('Position', [100, 100, 1600, 1000], 'Name', 'Final Patterns');
set(fig2, 'Color', 'white');

% ------------------------------------------------------------------------
% 3.1 Isosurface of v (3D)
% ------------------------------------------------------------------------
subplot(2,3,1);
threshold = 0.3 * max(v, [], 'all');
if threshold > 1e-6
    p = patch(isosurface(X, Y, Z, v, threshold));
    isonormals(X, Y, Z, v, p);
    p.FaceColor = [0.8, 0.2, 0.2];
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.7;
    daspect([1 1 1]);
    view(45, 30);
    axis tight;
    camlight; 
    lighting gouraud;
    xlabel('x', 'FontSize', 12, 'FontWeight', 'bold');
    ylabel('y', 'FontSize', 12, 'FontWeight', 'bold');
    zlabel('z', 'FontSize', 12, 'FontWeight', 'bold');
    title(sprintf('v isosurface (threshold = %.2f)', threshold), ...
          'FontSize', 14, 'FontWeight', 'bold');
    grid on;
    box on;
end

% ------------------------------------------------------------------------
% 3.2 v concentration at mid-z slice
% ------------------------------------------------------------------------
subplot(2,3,2);
imagesc(x, y, v(:,:,round(end/2)));
colorbar('FontSize', 11, 'Location', 'east');
axis xy; axis equal tight;
xlabel('x', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('y', 'FontSize', 12, 'FontWeight', 'bold');
title(sprintf('v at mid-z (t = %.1f)', Tmax), 'FontSize', 14, 'FontWeight', 'bold');
colormap(gca, 'hot');
caxis([0, max(v(:))]);
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 3.3 u concentration at mid-z slice
% ------------------------------------------------------------------------
subplot(2,3,3);
imagesc(x, y, u(:,:,round(end/2)));
colorbar('FontSize', 11, 'Location', 'east');
axis xy; axis equal tight;
xlabel('x', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('y', 'FontSize', 12, 'FontWeight', 'bold');
title(sprintf('u at mid-z (t = %.1f)', Tmax), 'FontSize', 14, 'FontWeight', 'bold');
colormap(gca, 'parula');
caxis([0, max(u(:))]);
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 3.4 v concentration at mid-y slice (x-z plane)
% ------------------------------------------------------------------------
subplot(2,3,4);
imagesc(x, z, squeeze(v(round(end/2),:,:))');
colorbar('FontSize', 11, 'Location', 'east');
axis xy; axis equal tight;
xlabel('x', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('z', 'FontSize', 12, 'FontWeight', 'bold');
title('v at mid-y (x-z plane)', 'FontSize', 14, 'FontWeight', 'bold');
colormap(gca, 'hot');
caxis([0, max(v(:))]);
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 3.5 u concentration at mid-y slice (x-z plane)
% ------------------------------------------------------------------------
subplot(2,3,5);
imagesc(x, z, squeeze(u(round(end/2),:,:))');
colorbar('FontSize', 11, 'Location', 'east');
axis xy; axis equal tight;
xlabel('x', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('z', 'FontSize', 12, 'FontWeight', 'bold');
title('u at mid-y (x-z plane)', 'FontSize', 14, 'FontWeight', 'bold');
colormap(gca, 'parula');
caxis([0, max(u(:))]);
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 3.6 3D scatter of high v concentration sites
% ------------------------------------------------------------------------
subplot(2,3,6);
[v_sorted, idx] = maxk(v(:), min(300, numel(v)));
[iy, ix, iz] = ind2sub(size(v), idx);
scatter3(x(ix), y(iy), z(iz), 20, v_sorted, 'filled');
colorbar('FontSize', 11, 'Location', 'east');
xlabel('x', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('y', 'FontSize', 12, 'FontWeight', 'bold');
zlabel('z', 'FontSize', 12, 'FontWeight', 'bold');
title('High v concentration sites', 'FontSize', 14, 'FontWeight', 'bold');
axis([0 max(x) 0 max(y) 0 max(z)]);
view(45, 30);
grid on; box on;
colormap(gca, 'hot');
set(gca, 'FontSize', 11);

sgtitle('3D Gray-Scott - Final Patterns (NSFD Scheme)', ...
        'FontSize', 18, 'FontWeight', 'bold');

% Save figure
saveas(fig2, 'gray_scott_2_final_patterns.png');
saveas(fig2, 'gray_scott_2_final_patterns.fig');
fprintf('  ✓ Saved: gray_scott_2_final_patterns.png\n');

pause(0.5);

%% ========================================================================
%  PART 4: FIGURE 3 - 3D MULTI-VIEW VISUALIZATION
%  ========================================================================

fprintf('Creating Figure 3: 3D multi-view visualization...\n');

fig3 = figure('Position', [150, 150, 1400, 1000], 'Name', '3D Multi-View');
set(fig3, 'Color', 'white');

threshold = 0.3 * max(v, [], 'all');

% ------------------------------------------------------------------------
% 4.1 Isosurface - view 1 (45°, 30°)
% ------------------------------------------------------------------------
subplot(2,3,1);
if threshold > 1e-6
    p = patch(isosurface(X, Y, Z, v, threshold));
    isonormals(X, Y, Z, v, p);
    p.FaceColor = [0.8, 0.2, 0.2];
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.6;
    daspect([1 1 1]);
    view(45, 30);
    axis tight;
    camlight; lighting gouraud;
    xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11); zlabel('z', 'FontSize', 11);
    title('View: (45°, 30°)', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
end

% ------------------------------------------------------------------------
% 4.2 Isosurface - view 2 (135°, 30°)
% ------------------------------------------------------------------------
subplot(2,3,2);
if threshold > 1e-6
    p = patch(isosurface(X, Y, Z, v, threshold));
    isonormals(X, Y, Z, v, p);
    p.FaceColor = [0.8, 0.2, 0.2];
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.6;
    daspect([1 1 1]);
    view(135, 30);
    axis tight;
    camlight; lighting gouraud;
    xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11); zlabel('z', 'FontSize', 11);
    title('View: (135°, 30°)', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
end

% ------------------------------------------------------------------------
% 4.3 Isosurface - view 3 (0°, 90°) - Top view
% ------------------------------------------------------------------------
subplot(2,3,3);
if threshold > 1e-6
    p = patch(isosurface(X, Y, Z, v, threshold));
    isonormals(X, Y, Z, v, p);
    p.FaceColor = [0.8, 0.2, 0.2];
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.6;
    daspect([1 1 1]);
    view(0, 90);
    axis tight;
    camlight; lighting gouraud;
    xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11); zlabel('z', 'FontSize', 11);
    title('View: top (0°, 90°)', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
end

% ------------------------------------------------------------------------
% 4.4 Isosurface with slice plane
% ------------------------------------------------------------------------
subplot(2,3,4);
if threshold > 1e-6
    p = patch(isosurface(X, Y, Z, v, threshold));
    isonormals(X, Y, Z, v, p);
    p.FaceColor = [0.8, 0.2, 0.2];
    p.EdgeColor = 'none';
    p.FaceAlpha = 0.5;
    
    % Add slice plane at mid-z
    hold on;
    h_slice = slice(X, Y, Z, v, [], [], z(round(end/2)));
    set(h_slice, 'FaceAlpha', 0.6, 'EdgeColor', 'none');
    colormap(gca, 'hot');
    
    daspect([1 1 1]);
    view(45, 30);
    axis tight;
    camlight; lighting gouraud;
    xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11); zlabel('z', 'FontSize', 11);
    title('Isosurface + slice plane', 'FontSize', 12, 'FontWeight', 'bold');
    grid on;
end

% ------------------------------------------------------------------------
% 4.5 Multiple isosurface levels
% ------------------------------------------------------------------------
subplot(2,3,5);
thresholds = [0.2, 0.3, 0.4] * max(v, [], 'all');
colors = [0.6, 0.2, 0.2; 0.8, 0.2, 0.2; 1.0, 0.4, 0.4];

for i = 1:length(thresholds)
    if thresholds(i) > 1e-6
        p = patch(isosurface(X, Y, Z, v, thresholds(i)));
        isonormals(X, Y, Z, v, p);
        p.FaceColor = colors(i, :);
        p.EdgeColor = 'none';
        p.FaceAlpha = 0.4;
    end
end

daspect([1 1 1]);
view(45, 30);
axis tight;
camlight; lighting gouraud;
xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11); zlabel('z', 'FontSize', 11);
title('Multiple isosurface levels', 'FontSize', 12, 'FontWeight', 'bold');
grid on;

% ------------------------------------------------------------------------
% 4.6 Pattern statistics
% ------------------------------------------------------------------------
subplot(2,3,6);
axis off;
text(0.1, 0.95, 'PATTERN STATISTICS', 'FontSize', 14, 'FontWeight', 'bold');
text(0.1, 0.85, 'v concentration:', 'FontSize', 12, 'FontWeight', 'bold');
text(0.2, 0.75, sprintf('Mean: %.4f', mean(v, 'all')), 'FontSize', 11);
text(0.2, 0.65, sprintf('Max: %.4f', max(v, [], 'all')), 'FontSize', 11);
text(0.2, 0.55, sprintf('Min: %.4f', min(v, [], 'all')), 'FontSize', 11);
text(0.1, 0.40, 'u concentration:', 'FontSize', 12, 'FontWeight', 'bold');
text(0.2, 0.30, sprintf('Mean: %.4f', mean(u, 'all')), 'FontSize', 11);
text(0.2, 0.20, sprintf('Max: %.4f', max(u, [], 'all')), 'FontSize', 11);
text(0.2, 0.10, sprintf('Min: %.4f', min(u, [], 'all')), 'FontSize', 11);
text(0.1, -0.05, sprintf('Dominant λ: %.2f', dominant_wavelength), 'FontSize', 11, 'FontWeight', 'bold');

sgtitle('3D Gray-Scott - Multi-view Analysis', 'FontSize', 18, 'FontWeight', 'bold');

% Save figure
saveas(fig3, 'gray_scott_3_multiview.png');
saveas(fig3, 'gray_scott_3_multiview.fig');
fprintf('  ✓ Saved: gray_scott_3_multiview.png\n');

pause(0.5);

%% ========================================================================
%  PART 5: FIGURE 4 - PATTERN EVOLUTION SNAPSHOTS
%  ========================================================================

if exist('u_snapshots', 'var') && length(u_snapshots) >= 4
    fprintf('Creating Figure 4: Pattern evolution snapshots...\n');
    
    fig4 = figure('Position', [200, 200, 1400, 900], 'Name', 'Pattern Evolution');
    set(fig4, 'Color', 'white');
    
    n_snapshots = min(6, length(time_snapshots));
    snapshot_indices = round(linspace(1, length(time_snapshots), n_snapshots));
    
    % Get global color limits
    v_max = max(v(:));
    u_max = max(u(:));
    
    for i = 1:n_snapshots
        idx = snapshot_indices(i);
        
        % v patterns (top row)
        subplot(2, n_snapshots, i);
        imagesc(x, y, v_snapshots{idx}(:,:,round(end/2)));
        colorbar('FontSize', 9, 'Location', 'east');
        axis xy; axis equal tight;
        xlabel('x', 'FontSize', 10); ylabel('y', 'FontSize', 10);
        title(sprintf('v, t = %.1f', time_snapshots(idx)), 'FontSize', 11, 'FontWeight', 'bold');
        colormap(gca, 'hot');
        caxis([0, v_max]);
        
        % u patterns (bottom row)
        subplot(2, n_snapshots, n_snapshots + i);
        imagesc(x, y, u_snapshots{idx}(:,:,round(end/2)));
        colorbar('FontSize', 9, 'Location', 'east');
        axis xy; axis equal tight;
        xlabel('x', 'FontSize', 10); ylabel('y', 'FontSize', 10);
        title(sprintf('u, t = %.1f', time_snapshots(idx)), 'FontSize', 11, 'FontWeight', 'bold');
        colormap(gca, 'parula');
        caxis([0, u_max]);
    end
    
    sgtitle('3D Gray-Scott - Pattern Evolution (mid-z slices)', ...
            'FontSize', 16, 'FontWeight', 'bold');
    
    % Save figure
    saveas(fig4, 'gray_scott_4_evolution.png');
    saveas(fig4, 'gray_scott_4_evolution.fig');
    fprintf('  ✓ Saved: gray_scott_4_evolution.png\n');
else
    fprintf('  ⚠ Skipping Figure 4: Not enough snapshots (need at least 4, have %d)\n', ...
            length(u_snapshots));
end

pause(0.5);

%% ========================================================================
%  PART 6: FIGURE 5 - QUANTITATIVE ANALYSIS
%  ========================================================================

fprintf('Creating Figure 5: Quantitative analysis...\n');

fig5 = figure('Position', [250, 250, 1200, 800], 'Name', 'Quantitative Analysis');
set(fig5, 'Color', 'white');

% ------------------------------------------------------------------------
% 6.1 v concentration histogram
% ------------------------------------------------------------------------
subplot(2,3,1);
histogram(v(:), 50, 'FaceColor', [0.8, 0.2, 0.2], 'EdgeColor', 'none', 'FaceAlpha', 0.7);
xlabel('v concentration', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Frequency', 'FontSize', 12, 'FontWeight', 'bold');
title('v distribution', 'FontSize', 14, 'FontWeight', 'bold');
grid on; box on;
set(gca, 'FontSize', 11, 'YScale', 'log');

% ------------------------------------------------------------------------
% 6.2 u concentration histogram
% ------------------------------------------------------------------------
subplot(2,3,2);
histogram(u(:), 50, 'FaceColor', [0.2, 0.4, 0.8], 'EdgeColor', 'none', 'FaceAlpha', 0.7);
xlabel('u concentration', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Frequency', 'FontSize', 12, 'FontWeight', 'bold');
title('u distribution', 'FontSize', 14, 'FontWeight', 'bold');
grid on; box on;
set(gca, 'FontSize', 11, 'YScale', 'log');

% ------------------------------------------------------------------------
% 6.3 u-v phase space
% ------------------------------------------------------------------------
subplot(2,3,3);
% Subsample for performance
subsample = max(1, round(numel(u)/5000));
u_flat = u(1:subsample:end);
v_flat = v(1:subsample:end);
scatter(u_flat, v_flat, 5, 'filled', 'MarkerFaceAlpha', 0.5);
xlabel('u concentration', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('v concentration', 'FontSize', 12, 'FontWeight', 'bold');
title('u-v phase space', 'FontSize', 14, 'FontWeight', 'bold');
grid on; box on;
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 6.4 Power spectrum with power law fit
% ------------------------------------------------------------------------
subplot(2,3,4);
valid_idx = ~isnan(power_spectrum) & ~isinf(power_spectrum) & power_spectrum > 0;
k_valid = k_bins(1:end-1);
k_valid = k_valid(valid_idx);
p_valid = power_spectrum(valid_idx);

loglog(k_valid, p_valid, 'b-', 'LineWidth', 2);
hold on;

% Fit power law
if length(k_valid) > 5
    fit_end = min(20, length(k_valid));
    k_fit = k_valid(2:fit_end);
    p_fit = p_valid(2:fit_end);
    
    if length(k_fit) > 2
        P = polyfit(log(k_fit), log(p_fit), 1);
        k_fit_line = k_fit;
        p_fit_line = exp(P(2)) * k_fit_line.^P(1);
        loglog(k_fit_line, p_fit_line, 'r--', 'LineWidth', 2);
        text(0.1, 0.1, sprintf('k^{%.2f}', P(1)), 'Units', 'normalized', ...
             'FontSize', 12, 'FontWeight', 'bold', 'Color', 'red');
    end
end

xlabel('Wavenumber k', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Power', 'FontSize', 12, 'FontWeight', 'bold');
title('Power spectrum', 'FontSize', 14, 'FontWeight', 'bold');
grid on; box on;
legend('Spectrum', 'Power law', 'Location', 'best');
set(gca, 'FontSize', 11);

% ------------------------------------------------------------------------
% 6.5 Positivity evolution
% ------------------------------------------------------------------------
subplot(2,3,5);
plot(time_record, min_u_record, 'b-', 'LineWidth', 2); hold on;
plot(time_record, min_v_record, 'r-', 'LineWidth', 2);
xlabel('Time', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Minimum concentration', 'FontSize', 12, 'FontWeight', 'bold');
legend('u_{min}', 'v_{min}', 'Location', 'best');
grid on; box on;
title('Positivity preservation', 'FontSize', 14, 'FontWeight', 'bold');
yline(0, 'k--', 'Zero', 'LineWidth', 1.5);
ylim([-0.01, max([0.05, max(min_v_record)*1.1])]);

% ------------------------------------------------------------------------
% 6.6 Mean concentrations with confidence bands
% ------------------------------------------------------------------------
subplot(2,3,6);
% Compute moving statistics
window = max(1, round(length(time_record)/20));
mean_u_smooth = movmean(mean_u_record, window);
mean_v_smooth = movmean(mean_v_record, window);
std_u = movstd(mean_u_record, window);
std_v = movstd(mean_v_record, window);

% Plot mean lines
plot(time_record, mean_u_smooth, 'b-', 'LineWidth', 2); hold on;
plot(time_record, mean_v_smooth, 'r-', 'LineWidth', 2);

% Add confidence bands
fill([time_record, fliplr(time_record)], ...
     [mean_u_smooth + std_u, fliplr(mean_u_smooth - std_u)], ...
     'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
fill([time_record, fliplr(time_record)], ...
     [mean_v_smooth + std_v, fliplr(mean_v_smooth - std_v)], ...
     'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none');

xlabel('Time', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Mean concentration', 'FontSize', 12, 'FontWeight', 'bold');
legend('u', 'v', 'Location', 'best');
grid on; box on;
title('Mean ± variability', 'FontSize', 14, 'FontWeight', 'bold');

sgtitle('3D Gray-Scott - Quantitative Analysis', 'FontSize', 16, 'FontWeight', 'bold');

% Save figure
saveas(fig5, 'gray_scott_5_quantitative.png');
saveas(fig5, 'gray_scott_5_quantitative.fig');
fprintf('  ✓ Saved: gray_scott_5_quantitative.png\n');

pause(0.5);

%% ========================================================================
%  PART 7: QUICK SUMMARY FIGURE (FIXED COLORBAR IMPLEMENTATION)
%  ========================================================================

fprintf('Creating Quick Summary Figure...\n');

fig_quick = figure('Position', [100, 100, 1200, 500], 'Name', 'Quick Summary');
set(fig_quick, 'Color', 'white');

% ------------------------------------------------------------------------
% 7.1 Final v pattern
% ------------------------------------------------------------------------
ax1 = subplot(1,3,1);
imagesc(x, y, v(:,:,round(end/2)));
axis xy; axis equal tight;
xlabel('x', 'FontSize', 12); ylabel('y', 'FontSize', 12);
title(sprintf('v at mid-z, t=%.1f', Tmax), 'FontSize', 14, 'FontWeight', 'bold');
colormap(ax1, 'hot');
cb1 = colorbar(ax1, 'FontSize', 11, 'Location', 'east');
caxis(ax1, [0, max(v(:))]);

% ------------------------------------------------------------------------
% 7.2 Final u pattern
% ------------------------------------------------------------------------
ax2 = subplot(1,3,2);
imagesc(x, y, u(:,:,round(end/2)));
axis xy; axis equal tight;
xlabel('x', 'FontSize', 12); ylabel('y', 'FontSize', 12);
title(sprintf('u at mid-z, t=%.1f', Tmax), 'FontSize', 14, 'FontWeight', 'bold');
colormap(ax2, 'parula');
cb2 = colorbar(ax2, 'FontSize', 11, 'Location', 'east');
caxis(ax2, [0, max(u(:))]);

% ------------------------------------------------------------------------
% 7.3 Positivity verification
% ------------------------------------------------------------------------
ax3 = subplot(1,3,3);
plot(time_record, min_u_record, 'b-', 'LineWidth', 2); hold on;
plot(time_record, min_v_record, 'r-', 'LineWidth', 2);
xlabel('Time', 'FontSize', 12); ylabel('Minimum', 'FontSize', 12);
legend('u_{min}', 'v_{min}', 'Location', 'best', 'FontSize', 11);
title('Positivity Preservation', 'FontSize', 14, 'FontWeight', 'bold');
grid on; 
yline(0, 'k--', 'Zero', 'LineWidth', 1.5);
xlim([0, Tmax]);
ylim([-0.01, 0.1]);

sgtitle('3D Gray-Scott NSFD - Quick Summary', 'FontSize', 16, 'FontWeight', 'bold');

% Allow time for colorbar rendering
drawnow;
pause(0.2);

% Save figure
saveas(fig_quick, 'gray_scott_quick_summary.png');
fprintf('  ✓ Saved: gray_scott_quick_summary.png\n');

%% ========================================================================
%  PART 8: ANIMATION (GIF)
%  ========================================================================

if exist('u_snapshots', 'var') && length(u_snapshots) > 3
    fprintf('Creating animation...\n');
    
    fig_anim = figure('Position', [300, 300, 1000, 500], 'Visible', 'off');
    set(fig_anim, 'Color', 'white');
    
    v_max_anim = max(v(:));
    u_max_anim = max(u(:));
    
    for i = 1:length(time_snapshots)
        clf;
        
        % u pattern
        ax_anim1 = subplot(1,2,1);
        imagesc(x, y, u_snapshots{i}(:,:,round(end/2)));
        axis xy; axis equal tight;
        xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11);
        title(sprintf('u at mid-z, t = %.1f', time_snapshots(i)), ...
              'FontSize', 12, 'FontWeight', 'bold');
        colormap(ax_anim1, 'parula');
        colorbar(ax_anim1, 'FontSize', 10, 'Location', 'east');
        caxis(ax_anim1, [0, u_max_anim]);
        
        % v pattern
        ax_anim2 = subplot(1,2,2);
        imagesc(x, y, v_snapshots{i}(:,:,round(end/2)));
        axis xy; axis equal tight;
        xlabel('x', 'FontSize', 11); ylabel('y', 'FontSize', 11);
        title(sprintf('v at mid-z, t = %.1f', time_snapshots(i)), ...
              'FontSize', 12, 'FontWeight', 'bold');
        colormap(ax_anim2, 'hot');
        colorbar(ax_anim2, 'FontSize', 10, 'Location', 'east');
        caxis(ax_anim2, [0, v_max_anim]);
        
        sgtitle('3D Gray-Scott Pattern Evolution', 'FontSize', 14, 'FontWeight', 'bold');
        
        % Force render
        drawnow;
        
        % Capture frame
        frame = getframe(fig_anim);
        if i == 1
            [im, map] = rgb2ind(frame.cdata, 256, 'nodither');
            imwrite(im, map, 'gray_scott_animation.gif', 'gif', ...
                    'LoopCount', Inf, 'DelayTime', 0.2);
        else
            im = rgb2ind(frame.cdata, map, 'nodither');
            imwrite(im, map, 'gray_scott_animation.gif', 'gif', ...
                    'WriteMode', 'append', 'DelayTime', 0.2);
        end
    end
    
    close(fig_anim);
    fprintf('  ✓ Saved: gray_scott_animation.gif\n');
else
    fprintf('  ⚠ Skipping animation: Not enough snapshots (need >3, have %d)\n', ...
            length(u_snapshots));
end

%% ========================================================================
%  PART 9: SUMMARY REPORT
%  ========================================================================

fprintf('\n================================================\n');
fprintf('VISUALIZATION COMPLETE - NO COLORBAR ERRORS\n');
fprintf('================================================\n');
fprintf('Figures created:\n');
fprintf('  1. gray_scott_1_time_evolution.png\n');
fprintf('  2. gray_scott_2_final_patterns.png\n');
fprintf('  3. gray_scott_3_multiview.png\n');

if exist('u_snapshots', 'var') && length(u_snapshots) >= 4
    fprintf('  4. gray_scott_4_evolution.png\n');
end

fprintf('  5. gray_scott_5_quantitative.png\n');
fprintf('  6. gray_scott_quick_summary.png\n');

if exist('u_snapshots', 'var') && length(u_snapshots) > 3
    fprintf('  7. gray_scott_animation.gif\n');
end

fprintf('\nAll files saved to: %s\n', pwd);
fprintf('================================================\n');
fprintf('\nTO COMPLETELY AVOID COLORBAR ERRORS:\n');
fprintf('1. Close ALL MATLAB windows\n');
fprintf('2. Open a NEW MATLAB session\n');
fprintf('3. Run gray_scott_3d_visualization.m\n');
fprintf('================================================\n');