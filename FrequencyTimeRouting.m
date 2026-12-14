function rout()
% =====================================================================
%  RouteTS: Frequency-Time Routing for Time Series Forecasting
%  ETTh1  |  K = full (pure frequency-domain), as per paper for ETT
%  Top-level is a FUNCTION so dlfeval can resolve local functions.
% =====================================================================
    clear; clc; rng(42);

    %% ---------------- 1. LOAD DATA ----------------
    opts = delimitedTextImportOptions("NumVariables", 8);
    opts.DataLines     = [2, Inf];
    opts.VariableNames = ["date","HUFL","HULL","MUFL","MULL","LUFL","LULL","OT"];
    opts.VariableTypes = ["datetime","double","double","double","double","double","double","double"];
    Tdata = readtable('ETTh1.csv', opts);
    X_raw = [Tdata.HUFL, Tdata.HULL, Tdata.MUFL, Tdata.MULL, ...
             Tdata.LUFL, Tdata.LULL, Tdata.OT];
    [N, C] = size(X_raw);
    fprintf('Loaded ETTh1 : %d timesteps, %d channels\n', N, C);

    %% ---------------- 2. SPLIT 7:1:2 ----------------
    n_train = floor(N*0.7);  n_val = floor(N*0.1);
    train_x = X_raw(1:n_train, :);
    val_x   = X_raw(n_train+1 : n_train+n_val, :);
    test_x  = X_raw(n_train+n_val+1 : end, :);

    mu_data = mean(train_x, 1);
    sd_data = std(train_x, 1);  sd_data(sd_data==0) = 1;
    train_x = (train_x - mu_data) ./ sd_data;
    val_x   = (val_x   - mu_data) ./ sd_data;
    test_x  = (test_x  - mu_data) ./ sd_data;

    %% ---------------- 3. HYPERPARAMETERS (paper) ----------------
    L          = 336;
    horizons   = [96, 192, 336, 720];
    K_setting  = inf;              % K = full
    max_epochs = 100;
    patience   = 12;
    batch_size = 32;
    lr_init    = 5e-3;

    fprintf('\n=== RouteTS Configuration ===\n');
    fprintf('Lookback L = %d | Horizons = %s | K = full\n', L, mat2str(horizons));
    fprintf('Batch/LR/Epochs/Patience = %d / %g / %d / %d\n\n', ...
            batch_size, lr_init, max_epochs, patience);

    %% ---------------- 4. TRAIN & TEST PER HORIZON ----------------
    results = zeros(numel(horizons), 3);

    for hi = 1:numel(horizons)
        T = horizons(hi);
        fprintf('\n========== Horizon T = %d ==========\n', T);

        [Xtr,Ytr] = make_windows(train_x, L, T);
        [Xva,Yva] = make_windows(val_x,   L, T);
        [Xte,Yte] = make_windows(test_x,  L, T);
        fprintf('Samples   : train=%d, val=%d, test=%d\n', ...
                size(Xtr,1), size(Xva,1), size(Xte,1));

        params = train_routeTS(Xtr, Ytr, Xva, Yva, T, L, K_setting, ...
                               max_epochs, patience, batch_size, lr_init);
        Ypred = predict_routeTS(params, Xte, T, L, K_setting);

        mse = mean((Ypred(:) - Yte(:)).^2);
        mae = mean(abs(Ypred(:) - Yte(:)));
        fprintf('Test MSE = %.4f | MAE = %.4f\n', mse, mae);
        results(hi,:) = [T, mse, mae];
    end

    %% ---------------- 5. SUMMARY ----------------
    fprintf('\n=== RouteTS on ETTh1 : Summary ===\n');
    fprintf('Horizon\t\tMSE\t\tMAE\n');
    for i = 1:numel(horizons)
        fprintf('%d\t\t%.4f\t\t%.4f\n', results(i,1), results(i,2), results(i,3));
    end
    fprintf('Average\t\t%.4f\t\t%.4f\n', mean(results(:,2)), mean(results(:,3)));
end
% =====================================================================
%                        LOCAL FUNCTIONS
% =====================================================================
function [X, Y] = make_windows(data, L, T)
    N = size(data,1);  Ch = size(data,2);
    n = N - L - T + 1;
    X = zeros(n, L, Ch);  Y = zeros(n, T, Ch);
    for i = 1:n
        X(i,:,:) = data(i      : i+L-1, :);
        Y(i,:,:) = data(i+L    : i+L+T-1, :);
    end
end

% --------------------------------------------------------------------
function params = train_routeTS(Xtr,Ytr,Xva,Yva,T,L,K,...
                                max_epochs,patience,batch_size,lr)
    B  = size(Xtr,1);
    F  = floor(L/2) + 1;
    Fp = floor(T/2) + 1;
    H  = 256;

    % No custom dlarray format labels
    params.WR = dlarray(randn(F,Fp) * sqrt(2/(F+Fp)));
    params.WI = dlarray(randn(F,Fp) * sqrt(2/(F+Fp)));
    params.W1 = dlarray(randn(L,H)  * sqrt(2/(L+H)));
    params.b1 = dlarray(zeros(1,H));
    params.W2 = dlarray(randn(H,T)  * sqrt(2/(H+T)));
    params.b2 = dlarray(zeros(1,T));

    fields = fieldnames(params);
    m_state = struct(); v_state = struct();
    for i = 1:numel(fields)
        f = fields{i};
        m_state.(f) = zeros(size(extractdata(params.(f))));
        v_state.(f) = zeros(size(extractdata(params.(f))));
    end

    beta1=0.9; beta2=0.999; eps_a=1e-8; step=0;
    best_val = inf; best_params = params; wait = 0;

    for epoch = 1:max_epochs
        idx = randperm(B);
        Xtr_s = Xtr(idx,:,:);  Ytr_s = Ytr(idx,:,:);
        ep_loss = 0; nb = 0;

        for bi = 1:batch_size:B
            bidx = bi : min(bi+batch_size-1, B);
            Xb = Xtr_s(bidx,:,:);   Yb = Ytr_s(bidx,:,:);

            [loss, grads] = dlfeval(@loss_and_grads, params, Xb, Yb, K, T, L);

            step = step + 1;
            for i = 1:numel(fields)
                f = fields{i};
                g = extractdata(grads.(f));
                m_state.(f) = beta1*m_state.(f) + (1-beta1)*g;
                v_state.(f) = beta2*v_state.(f) + (1-beta2)*g.^2;
                m_hat = m_state.(f)/(1-beta1^step);
                v_hat = v_state.(f)/(1-beta2^step);
                params.(f) = params.(f) - lr*dlarray(m_hat./(sqrt(v_hat)+eps_a));
            end
            ep_loss = ep_loss + double(extractdata(loss));
            nb = nb + 1;
        end

        val_loss = eval_routeTS(params, Xva, Yva, K, T, L);
        if mod(epoch,10)==0 || epoch==1
            fprintf('  Epoch %3d : train=%.4f  val=%.4f\n', ...
                    epoch, ep_loss/nb, val_loss);
        end

        if val_loss < best_val
            best_val = val_loss; best_params = params; wait = 0;
        else
            wait = wait + 1;
            if wait >= patience
                fprintf('  Early-stop at epoch %d (best val=%.4f)\n', ...
                        epoch, best_val);
                break;
            end
        end
    end
    params = best_params;
end

% --------------------------------------------------------------------
function [loss, grads] = loss_and_grads(params, X, Y, K, T, L)
    Ypred = forward_pass(params, X, T, L, K);     % dlarray [B,T,C]
    Y_dl  = dlarray(Y);
    diff  = Ypred - Y_dl;
    loss  = sum(diff.^2, 'all') / numel(Y);
    grads = dlgradient(loss, params);
end

% --------------------------------------------------------------------
function val_loss = eval_routeTS(params, X, Y, K, T, L)
    p = extract_params(params);
    Ypred = forward_pass(p, X, T, L, K);
    val_loss = mean((Ypred(:) - Y(:)).^2);
end

function Ypred = predict_routeTS(params, X, T, L, K)
    p = extract_params(params);
    Ypred = forward_pass(p, X, T, L, K);
end

function p = extract_params(params)
    f = fieldnames(params);
    for i = 1:numel(f)
        p.(f{i}) = extractdata(params.(f{i}));
    end
end

% --------------------------------------------------------------------
function Ypred = forward_pass(params, X, T, L, K)
    B  = size(X,1);  C = size(X,3);
    F  = floor(L/2) + 1;
    Fp = floor(T/2) + 1;

    %% (A) RevIN
    mu    = mean(X, 2);
    sigma = std(X, 0, 2);
    sigma = max(sigma, 1e-5);
    X_norm = (X - mu) ./ sigma;                    % [B,L,C]

    %% (B) rFFT
    Xf = fft(X_norm, [], 2);                       % [B,L,C]
    Xf = Xf(:, 1:F, :);                            % [B,F,C]

    %% (C) Amplitude routing
    A = abs(Xf);
    if isinf(K)
        M = ones(size(A));
    elseif K == 0
        M = zeros(size(A));
    else
        M = zeros(size(A));
        for b = 1:B
            for c = 1:C
                [~, si] = sort(A(b,:,c), 'descend');
                M(b, si(1:K), c) = 1;
            end
        end
    end
    Xf_freq = Xf .* M;
    Xf_time = Xf .* (1 - M);

    %% (D) Frequency Branch
    XR = real(Xf_freq);  XI = imag(Xf_freq);
    XR_flat = reshape(permute(XR, [1 3 2]), B*C, F);
    XI_flat = reshape(permute(XI, [1 3 2]), B*C, F);

    YR = XR_flat * params.WR - XI_flat * params.WI;
    YI = XR_flat * params.WI + XI_flat * params.WR;

    YR_full = [YR,  YR(:, Fp-1:-1:2)];
    YI_full = [YI, -YI(:, Fp-1:-1:2)];

    nT = 0:(T-1);  kT = 0:(T-1);
    MC = cos(2*pi * (kT' * nT) / T) / T;
    MS = sin(2*pi * (kT' * nT) / T) / T;
    Yf_time = YR_full * MC - YI_full * MS;

    Yf = permute(reshape(Yf_time, B, C, T), [1 3 2]);

    %% (E) Time Branch
    XRt = real(Xf_time);  XIt = imag(Xf_time);
    XR_full = cat(2, XRt,  XRt(:, F-1:-1:2, :));
    XI_full = cat(2, XIt, -XIt(:, F-1:-1:2, :));

    XR_full_flat = reshape(permute(XR_full, [1 3 2]), B*C, L);
    XI_full_flat = reshape(permute(XI_full, [1 3 2]), B*C, L);

    nL = 0:(L-1);  kL = 0:(L-1);
    MCL = cos(2*pi * (kL' * nL) / L) / L;
    MSL = sin(2*pi * (kL' * nL) / L) / L;
    Xtime_flat = XR_full_flat * MCL - XI_full_flat * MSL;

    h = Xtime_flat * params.W1 + params.b1;
    h = 0.5 * h .* (1 + tanh(sqrt(2/pi)*(h + 0.044715*h.^3)));
    Yt_flat = h * params.W2 + params.b2;
    Yt = permute(reshape(Yt_flat, B, C, T), [1 3 2]);

    %% (F) Aggregation + iRevIN
    Ypred = (Yf + Yt) .* sigma + mu;
end