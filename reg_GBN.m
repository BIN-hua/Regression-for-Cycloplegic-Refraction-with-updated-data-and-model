%% Gaussian Process Regression (GPR) - Predicting DS, J0, J45, SE (full visualization)
% Input features: Age, AL, KST, K1K2-sum, NEV
% Build four GPR models to predict DS, J0, J45, SE
% Evaluation metrics: RMSE, MAE, R²
% Additional: absolute error within ±0.25/0.50/1.00 D, diagnostic performance of SE,
%             subgroup RMSE/MAE by refractive status, Bland-Altman plots,
%             subgroup analysis by age and AL, ablation study (removing NEV)
% Dataset: data_PREALL.xlsx
% Method: fitrgp with hyperparameter optimization

clear; clc; close all;

%% 1. Read Excel data
filename = 'data_addition.xlsx';
data = readtable(filename, 'VariableNamingRule', 'preserve');

% Locate columns by name
varNames = data.Properties.VariableNames;
idxID  = find(contains(varNames, 'ID'));                     % Patient ID for GEE (reserved)
idxAge = find(contains(varNames, 'Age') & ~contains(varNames, 'AgeX'));
idxAL  = find(contains(varNames, 'AL'));
idxKST = find(contains(varNames, 'KST'));
idxK1K2sum = find(contains(varNames, 'K1K2-sum'));
idxNEV = find(contains(varNames, 'NEV') & ~contains(varNames, 'NEV-raw'));
idxDS  = find(contains(varNames, 'DS'));
idxJ0  = find(contains(varNames, 'J0') & ~contains(varNames, 'J45'));
idxJ45 = find(contains(varNames, 'J45'));
idxSE  = find(contains(varNames, 'SE'));

% Extract numeric data
Age        = data{:, idxAge};
AL         = data{:, idxAL};
KST        = data{:, idxKST};
K1K2_sum   = data{:, idxK1K2sum};
NEV        = data{:, idxNEV};
DS         = data{:, idxDS};
J0         = data{:, idxJ0};
J45        = data{:, idxJ45};
SE         = data{:, idxSE};

%% 2. Combine features and targets, remove missing values
X = [Age, AL, KST, K1K2_sum, NEV];
Y = [DS, J0, J45, SE];
validRows = ~any(isnan(X),2) & ~any(isnan(Y),2);
X = X(validRows, :);
Y = Y(validRows, :);
% Update individual variables for later use (e.g., age, AL, NEV)
Age = Age(validRows);
AL  = AL(validRows);
KST = KST(validRows);
K1K2_sum = K1K2_sum(validRows);
NEV = NEV(validRows);
DS  = DS(validRows);
J0  = J0(validRows);
J45 = J45(validRows);
SE  = SE(validRows);

n = size(X,1);
fprintf('Valid samples: %d\n', n);
if n < 10
    error('Too few valid samples (%d), at least 10 required.', n);
end

Y_DS  = Y(:,1);
Y_J0  = Y(:,2);
Y_J45 = Y(:,3);
Y_SE  = Y(:,4);

%% 3. Feature correlation heatmap (Vis 1)
figure('Name', 'Feature Correlation Heatmap', 'NumberTitle', 'off', 'Position', [100,100,600,500]);
featureNames = {'Age','AL','KST','K1K2-sum','NEV'};
R = corrcoef(X);
imagesc(R, [-1,1]);
colormap('jet'); 
colorbar;
set(gca, 'XTick', 1:5, 'XTickLabel', featureNames, ...
         'YTick', 1:5, 'YTickLabel', featureNames);
title('Input Feature Correlation Matrix');
for i = 1:5
    for j = 1:5
        text(j, i, sprintf('%.2f', R(i,j)), ...
            'HorizontalAlignment', 'center', ...
            'Color', 'white', 'FontWeight', 'bold');
    end
end
axis square;

%% 4. Train/test split (70% training, 30% test)
rng(42);
idx = randperm(n);
trainRatio = 0.7;
nTrain = floor(n * trainRatio);
nTest = n - nTrain;

if nTrain < 1 || nTest < 1
    error('Training or test set is empty, increase data or adjust split ratio.');
end

X_train = X(idx(1:nTrain), :);
X_test  = X(idx(nTrain+1:end), :);
Y_DS_train = Y_DS(idx(1:nTrain));
Y_DS_test  = Y_DS(idx(nTrain+1:end));
Y_J0_train = Y_J0(idx(1:nTrain));
Y_J0_test  = Y_J0(idx(nTrain+1:end));
Y_J45_train = Y_J45(idx(1:nTrain));
Y_J45_test  = Y_J45(idx(nTrain+1:end));
Y_SE_train = Y_SE(idx(1:nTrain));
Y_SE_test  = Y_SE(idx(nTrain+1:end));

% Keep test set age and AL for subgroup analysis
age_test = X_test(:,1);
AL_test  = X_test(:,2);

fprintf('Training samples: %d, Test samples: %d\n', nTrain, nTest);

%% 5. Standardize features (recommended for GPR)
[X_train_norm, mu, sigma] = zscore(X_train);
X_test_norm = (X_test - mu) ./ sigma;
fprintf('Feature standardization completed.\n');

%% 6. Select kernel scale via 5-fold cross-validation
fprintf('\nSelecting kernel scale via 5-fold CV...\n');

sigmaValues = logspace(-1, 1, 7);  % 0.1 to 10
cvMSE_DS  = zeros(length(sigmaValues),1);
cvMSE_J0  = zeros(length(sigmaValues),1);
cvMSE_J45 = zeros(length(sigmaValues),1);
cvMSE_SE  = zeros(length(sigmaValues),1);

for i = 1:length(sigmaValues)
    rng(42);
    gpr = fitrgp(X_train_norm, Y_DS_train, ...
        'KernelFunction', 'squaredexponential', ...
        'KernelParameters', [sigmaValues(i); 1], ...
        'Standardize', false, 'CrossVal', 'on', 'KFold', 5);
    cvMSE_DS(i) = kfoldLoss(gpr);
    
    rng(42);
    gpr = fitrgp(X_train_norm, Y_J0_train, ...
        'KernelFunction', 'squaredexponential', ...
        'KernelParameters', [sigmaValues(i); 1], ...
        'Standardize', false, 'CrossVal', 'on', 'KFold', 5);
    cvMSE_J0(i) = kfoldLoss(gpr);
    
    rng(42);
    gpr = fitrgp(X_train_norm, Y_J45_train, ...
        'KernelFunction', 'squaredexponential', ...
        'KernelParameters', [sigmaValues(i); 1], ...
        'Standardize', false, 'CrossVal', 'on', 'KFold', 5);
    cvMSE_J45(i) = kfoldLoss(gpr);
    
    rng(42);
    gpr = fitrgp(X_train_norm, Y_SE_train, ...
        'KernelFunction', 'squaredexponential', ...
        'KernelParameters', [sigmaValues(i); 1], ...
        'Standardize', false, 'CrossVal', 'on', 'KFold', 5);
    cvMSE_SE(i) = kfoldLoss(gpr);
end

[~, bestIdx_DS]  = min(cvMSE_DS);
[~, bestIdx_J0]  = min(cvMSE_J0);
[~, bestIdx_J45] = min(cvMSE_J45);
[~, bestIdx_SE]  = min(cvMSE_SE);
bestSigma_DS  = sigmaValues(bestIdx_DS);
bestSigma_J0  = sigmaValues(bestIdx_J0);
bestSigma_J45 = sigmaValues(bestIdx_J45);
bestSigma_SE  = sigmaValues(bestIdx_SE);

fprintf('Best Sigma: DS=%.3f, J0=%.3f, J45=%.3f, SE=%.3f\n', ...
    bestSigma_DS, bestSigma_J0, bestSigma_J45, bestSigma_SE);

% Training performance curves (CV error vs kernel scale)
figure('Name', 'GPR CV Error vs Kernel Scale', 'NumberTitle', 'off', 'Position', [150,150,1600,400]);
subplot(1,4,1);
semilogx(sigmaValues, cvMSE_DS, 'b-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
xlabel('Kernel Scale'); ylabel('5-fold CV MSE'); title('DS Model'); grid on; hold on;
plot(bestSigma_DS, cvMSE_DS(bestIdx_DS), 'rs', 'MarkerSize', 12, 'LineWidth', 2);
legend('CV MSE', 'Best', 'Location', 'northeast');

subplot(1,4,2);
semilogx(sigmaValues, cvMSE_J0, 'r-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
xlabel('Kernel Scale'); ylabel('5-fold CV MSE'); title('J0 Model'); grid on; hold on;
plot(bestSigma_J0, cvMSE_J0(bestIdx_J0), 'rs', 'MarkerSize', 12, 'LineWidth', 2);
legend('CV MSE', 'Best', 'Location', 'northeast');

subplot(1,4,3);
semilogx(sigmaValues, cvMSE_J45, 'g-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'g');
xlabel('Kernel Scale'); ylabel('5-fold CV MSE'); title('J45 Model'); grid on; hold on;
plot(bestSigma_J45, cvMSE_J45(bestIdx_J45), 'rs', 'MarkerSize', 12, 'LineWidth', 2);
legend('CV MSE', 'Best', 'Location', 'northeast');

subplot(1,4,4);
semilogx(sigmaValues, cvMSE_SE, 'm-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'm');
xlabel('Kernel Scale'); ylabel('5-fold CV MSE'); title('SE Model'); grid on; hold on;
plot(bestSigma_SE, cvMSE_SE(bestIdx_SE), 'rs', 'MarkerSize', 12, 'LineWidth', 2);
legend('CV MSE', 'Best', 'Location', 'northeast');
sgtitle('GPR Cross-Validation Error vs Kernel Scale');

%% 7. Train final GPR models with optimized hyperparameters
rng(42);
gpr_DS = fitrgp(X_train_norm, Y_DS_train, ...
    'KernelFunction', 'squaredexponential', ...
    'KernelParameters', [bestSigma_DS; 1], ...
    'Standardize', false, ...
    'OptimizeHyperparameters', 'auto', ...
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement', ...
                                                 'MaxObjectiveEvaluations', 15, 'Verbose', 0));

rng(42);
gpr_J0 = fitrgp(X_train_norm, Y_J0_train, ...
    'KernelFunction', 'squaredexponential', ...
    'KernelParameters', [bestSigma_J0; 1], ...
    'Standardize', false, ...
    'OptimizeHyperparameters', 'auto', ...
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement', ...
                                                 'MaxObjectiveEvaluations', 15, 'Verbose', 0));

rng(42);
gpr_J45 = fitrgp(X_train_norm, Y_J45_train, ...
    'KernelFunction', 'squaredexponential', ...
    'KernelParameters', [bestSigma_J45; 1], ...
    'Standardize', false, ...
    'OptimizeHyperparameters', 'auto', ...
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement', ...
                                                 'MaxObjectiveEvaluations', 15, 'Verbose', 0));

rng(42);
gpr_SE = fitrgp(X_train_norm, Y_SE_train, ...
    'KernelFunction', 'squaredexponential', ...
    'KernelParameters', [bestSigma_SE; 1], ...
    'Standardize', false, ...
    'OptimizeHyperparameters', 'auto', ...
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement', ...
                                                 'MaxObjectiveEvaluations', 15, 'Verbose', 0));

fprintf('\nFinal GPR models trained (with hyperparameter optimization).\n');

%% 8. Predict on test set
pred_DS  = predict(gpr_DS,  X_test_norm);
pred_J0  = predict(gpr_J0,  X_test_norm);
pred_J45 = predict(gpr_J45, X_test_norm);
pred_SE  = predict(gpr_SE,  X_test_norm);

pred_DS  = pred_DS(:);
pred_J0  = pred_J0(:);
pred_J45 = pred_J45(:);
pred_SE  = pred_SE(:);

%% 9. Calculate evaluation metrics
calcMetrics = @(y_true, y_pred) ...
    struct('RMSE', sqrt(mean((y_true - y_pred).^2)), ...
           'MAE', mean(abs(y_true - y_pred)), ...
           'R2', 1 - sum((y_true - y_pred).^2) / sum((y_true - mean(y_true)).^2));

metrics_DS  = calcMetrics(Y_DS_test,  pred_DS);
metrics_J0  = calcMetrics(Y_J0_test,  pred_J0);
metrics_J45 = calcMetrics(Y_J45_test, pred_J45);
metrics_SE  = calcMetrics(Y_SE_test,  pred_SE);

%% 10. Print overall metrics
fprintf('\n========== GPR Test Results ==========\n');
fprintf('Target: DS\n  RMSE = %.4f, MAE = %.4f, R² = %.4f\n', metrics_DS.RMSE, metrics_DS.MAE, metrics_DS.R2);
fprintf('Target: J0\n  RMSE = %.4f, MAE = %.4f, R² = %.4f\n', metrics_J0.RMSE, metrics_J0.MAE, metrics_J0.R2);
fprintf('Target: J45\n  RMSE = %.4f, MAE = %.4f, R² = %.4f\n', metrics_J45.RMSE, metrics_J45.MAE, metrics_J45.R2);
fprintf('Target: SE\n  RMSE = %.4f, MAE = %.4f, R² = %.4f\n', metrics_SE.RMSE, metrics_SE.MAE, metrics_SE.R2);

%% ================== Error within thresholds ==================
abs_error_DS  = abs(Y_DS_test  - pred_DS);
abs_error_J0  = abs(Y_J0_test  - pred_J0);
abs_error_J45 = abs(Y_J45_test - pred_J45);
abs_error_SE  = abs(Y_SE_test  - pred_SE);

thresh = [0.25, 0.50, 1.00];
props_DS  = arrayfun(@(t) mean(abs_error_DS  <= t)*100, thresh);
props_J0  = arrayfun(@(t) mean(abs_error_J0  <= t)*100, thresh);
props_J45 = arrayfun(@(t) mean(abs_error_J45 <= t)*100, thresh);
props_SE  = arrayfun(@(t) mean(abs_error_SE  <= t)*100, thresh);

fprintf('\n========== Proportion of eyes within error thresholds ==========\n');
fprintf('Target      | ±0.25D | ±0.50D | ±1.00D\n');
fprintf('------------------------------------------------\n');
fprintf('DS         | %6.2f%% | %6.2f%% | %6.2f%%\n', props_DS);
fprintf('J0         | %6.2f%% | %6.2f%% | %6.2f%%\n', props_J0);
fprintf('J45        | %6.2f%% | %6.2f%% | %6.2f%%\n', props_J45);
fprintf('SE         | %6.2f%% | %6.2f%% | %6.2f%%\n', props_SE);
fprintf('------------------------------------------------\n');

%% ================== Diagnostic performance of SE ==================
myopia_threshold = -0.50;
hyperopia_threshold = +0.50;

true_myopia = Y_SE_test <= myopia_threshold;
true_hyperopia = Y_SE_test >= hyperopia_threshold;
pred_myopia = pred_SE <= myopia_threshold;
pred_hyperopia = pred_SE >= hyperopia_threshold;

TP_myopia = sum(true_myopia & pred_myopia);
TN_myopia = sum(~true_myopia & ~pred_myopia);
FP_myopia = sum(~true_myopia & pred_myopia);
FN_myopia = sum(true_myopia & ~pred_myopia);

sens_myopia = TP_myopia / (TP_myopia + FN_myopia) * 100;
spec_myopia = TN_myopia / (TN_myopia + FP_myopia) * 100;
PPV_myopia  = TP_myopia / (TP_myopia + FP_myopia) * 100;
NPV_myopia  = TN_myopia / (TN_myopia + FN_myopia) * 100;
FNR_myopia  = 100 - sens_myopia;

TP_hyper = sum(true_hyperopia & pred_hyperopia);
TN_hyper = sum(~true_hyperopia & ~pred_hyperopia);
FP_hyper = sum(~true_hyperopia & pred_hyperopia);
FN_hyper = sum(true_hyperopia & ~pred_hyperopia);

sens_hyper = TP_hyper / (TP_hyper + FN_hyper) * 100;
spec_hyper = TN_hyper / (TN_hyper + FP_hyper) * 100;
PPV_hyper  = TP_hyper / (TP_hyper + FP_hyper) * 100;
NPV_hyper  = TN_hyper / (TN_hyper + FN_hyper) * 100;
FNR_hyper  = 100 - sens_hyper;

fprintf('\n========== SE Screening Performance ==========\n');
fprintf('Myopia threshold: SE ≤ %.2f D, Hyperopia threshold: SE ≥ %.2f D\n', myopia_threshold, hyperopia_threshold);
fprintf('-------------------------------------------------------------\n');
fprintf('Metric         | Myopia (SE≤%.2f) | Hyperopia (SE≥%.2f)\n', myopia_threshold, hyperopia_threshold);
fprintf('-------------------------------------------------------------\n');
fprintf('Sensitivity     | %10.2f%%       | %10.2f%%\n', sens_myopia, sens_hyper);
fprintf('Specificity     | %10.2f%%       | %10.2f%%\n', spec_myopia, spec_hyper);
fprintf('PPV             | %10.2f%%       | %10.2f%%\n', PPV_myopia, PPV_hyper);
fprintf('NPV             | %10.2f%%       | %10.2f%%\n', NPV_myopia, NPV_hyper);
fprintf('False Neg Rate  | %10.2f%%       | %10.2f%%\n', FNR_myopia, FNR_hyper);
fprintf('-------------------------------------------------------------\n');
fprintf('Myopia: TP=%d, FP=%d, TN=%d, FN=%d (total test %d)\n', TP_myopia, FP_myopia, TN_myopia, FN_myopia, nTest);
fprintf('Hyperopia: TP=%d, FP=%d, TN=%d, FN=%d (total test %d)\n', TP_hyper, FP_hyper, TN_hyper, FN_hyper, nTest);

%% ================== Subgroup RMSE/MAE by refractive status ==================
group_myopia = Y_SE_test <= myopia_threshold;
group_emmetropia = (Y_SE_test > myopia_threshold) & (Y_SE_test < hyperopia_threshold);
group_hyperopia = Y_SE_test >= hyperopia_threshold;

targets = {'DS', 'J0', 'J45', 'SE'};
y_true_all = {Y_DS_test, Y_J0_test, Y_J45_test, Y_SE_test};
y_pred_all = {pred_DS, pred_J0, pred_J45, pred_SE};

GroupNames = {'Myopia', 'Emmetropia', 'Hyperopia'};
group_idx = {group_myopia; group_emmetropia; group_hyperopia};

RMSE_table = zeros(4,3);
MAE_table  = zeros(4,3);

for m = 1:4
    yt = y_true_all{m};
    yp = y_pred_all{m};
    for g = 1:3
        idx_g = group_idx{g};
        if sum(idx_g) > 0
            err = yt(idx_g) - yp(idx_g);
            RMSE_table(m,g) = sqrt(mean(err.^2));
            MAE_table(m,g)  = mean(abs(err));
        else
            RMSE_table(m,g) = NaN;
            MAE_table(m,g)  = NaN;
        end
    end
end

fprintf('\n========== Model Errors by Refractive Group ==========\n');
fprintf('Grouping based on true SE (Myopia ≤%.2f, Emmetropia %.2f~%.2f, Hyperopia ≥%.2f)\n', ...
    myopia_threshold, myopia_threshold, hyperopia_threshold, hyperopia_threshold);
fprintf('---------------------------------------------------------------------\n');
fprintf('Model   | Group          N     RMSE      MAE\n');
fprintf('---------------------------------------------------------------------\n');
for m = 1:4
    for g = 1:3
        n_group = sum(group_idx{g});
        fprintf('%-6s | %-12s %4d   %8.4f  %8.4f\n', ...
            targets{m}, GroupNames{g}, n_group, RMSE_table(m,g), MAE_table(m,g));
    end
    if m < 4
        fprintf('---------------------------------------------------------------------\n');
    end
end
fprintf('---------------------------------------------------------------------\n');

%% 11. Comprehensive visualization panel (test set)
figure('Name', 'GPR - Test Set Detailed Analysis', ...
       'NumberTitle', 'off', 'Position', [50,50,1400,1100]);

% Row1: predicted vs true scatter
subplot(4,3,1);
scatter(Y_DS_test, pred_DS, 20, 'filled'); hold on;
plot([min(Y_DS_test), max(Y_DS_test)], [min(Y_DS_test), max(Y_DS_test)], 'r--', 'LineWidth', 1.5);
xlabel('True DS'); ylabel('Predicted DS'); title(sprintf('DS (R²=%.3f)', metrics_DS.R2));
axis equal; grid on;

subplot(4,3,4);
scatter(Y_J0_test, pred_J0, 20, 'filled'); hold on;
plot([min(Y_J0_test), max(Y_J0_test)], [min(Y_J0_test), max(Y_J0_test)], 'r--', 'LineWidth', 1.5);
xlabel('True J0'); ylabel('Predicted J0'); title(sprintf('J0 (R²=%.3f)', metrics_J0.R2));
axis equal; grid on;

subplot(4,3,7);
scatter(Y_J45_test, pred_J45, 20, 'filled'); hold on;
plot([min(Y_J45_test), max(Y_J45_test)], [min(Y_J45_test), max(Y_J45_test)], 'r--', 'LineWidth', 1.5);
xlabel('True J45'); ylabel('Predicted J45'); title(sprintf('J45 (R²=%.3f)', metrics_J45.R2));
axis equal; grid on;

subplot(4,3,10);
scatter(Y_SE_test, pred_SE, 20, 'filled'); hold on;
plot([min(Y_SE_test), max(Y_SE_test)], [min(Y_SE_test), max(Y_SE_test)], 'r--', 'LineWidth', 1.5);
xlabel('True SE'); ylabel('Predicted SE'); title(sprintf('SE (R²=%.3f)', metrics_SE.R2));
axis equal; grid on;

% Row2: residual histogram
subplot(4,3,2);
res_DS = Y_DS_test - pred_DS;
histogram(res_DS, 15, 'FaceColor', 'b', 'EdgeColor', 'k');
xlabel('Residual DS'); ylabel('Frequency'); title(sprintf('DS Residual (RMSE=%.3f)', metrics_DS.RMSE));
grid on;

subplot(4,3,5);
res_J0 = Y_J0_test - pred_J0;
histogram(res_J0, 15, 'FaceColor', 'r', 'EdgeColor', 'k');
xlabel('Residual J0'); ylabel('Frequency'); title(sprintf('J0 Residual (RMSE=%.3f)', metrics_J0.RMSE));
grid on;

subplot(4,3,8);
res_J45 = Y_J45_test - pred_J45;
histogram(res_J45, 15, 'FaceColor', 'g', 'EdgeColor', 'k');
xlabel('Residual J45'); ylabel('Frequency'); title(sprintf('J45 Residual (RMSE=%.3f)', metrics_J45.RMSE));
grid on;

subplot(4,3,11);
res_SE = Y_SE_test - pred_SE;
histogram(res_SE, 15, 'FaceColor', 'm', 'EdgeColor', 'k');
xlabel('Residual SE'); ylabel('Frequency'); title(sprintf('SE Residual (RMSE=%.3f)', metrics_SE.RMSE));
grid on;

% Row3: sorted comparison
subplot(4,3,3);
[sorted_DS, sortIdx_DS] = sort(Y_DS_test);
plot(sorted_DS, 'b-', 'LineWidth', 1.5); hold on;
plot(pred_DS(sortIdx_DS), 'r--', 'LineWidth', 1.5);
xlabel('Sorted Sample'); ylabel('DS'); legend({'True','Predicted'}, 'Location','best'); grid on;

subplot(4,3,6);
[sorted_J0, sortIdx_J0] = sort(Y_J0_test);
plot(sorted_J0, 'b-', 'LineWidth', 1.5); hold on;
plot(pred_J0(sortIdx_J0), 'r--', 'LineWidth', 1.5);
xlabel('Sorted Sample'); ylabel('J0'); legend({'True','Predicted'}, 'Location','best'); grid on;

subplot(4,3,9);
[sorted_J45, sortIdx_J45] = sort(Y_J45_test);
plot(sorted_J45, 'b-', 'LineWidth', 1.5); hold on;
plot(pred_J45(sortIdx_J45), 'r--', 'LineWidth', 1.5);
xlabel('Sorted Sample'); ylabel('J45'); legend({'True','Predicted'}, 'Location','best'); grid on;

subplot(4,3,12);
[sorted_SE, sortIdx_SE] = sort(Y_SE_test);
plot(sorted_SE, 'b-', 'LineWidth', 1.5); hold on;
plot(pred_SE(sortIdx_SE), 'r--', 'LineWidth', 1.5);
xlabel('Sorted Sample'); ylabel('SE'); legend({'True','Predicted'}, 'Location','best'); grid on;

sgtitle('GPR - Test Set Detailed Analysis');

%% 12. Residual vs predicted
figure('Name', 'Residual vs Predicted', 'NumberTitle', 'off', 'Position', [150,150,1600,400]);
subplot(1,4,1);
scatter(pred_DS, res_DS, 20, 'filled');
xlabel('Predicted DS'); ylabel('Residual DS'); title('DS Residual vs Predicted');
refline(0,0); grid on;

subplot(1,4,2);
scatter(pred_J0, res_J0, 20, 'filled');
xlabel('Predicted J0'); ylabel('Residual J0'); title('J0 Residual vs Predicted');
refline(0,0); grid on;

subplot(1,4,3);
scatter(pred_J45, res_J45, 20, 'filled');
xlabel('Predicted J45'); ylabel('Residual J45'); title('J45 Residual vs Predicted');
refline(0,0); grid on;

subplot(1,4,4);
scatter(pred_SE, res_SE, 20, 'filled');
xlabel('Predicted SE'); ylabel('Residual SE'); title('SE Residual vs Predicted');
refline(0,0); grid on;

%% 13. Model performance comparison
figure('Name', 'Model Performance Comparison', 'NumberTitle', 'off', 'Position', [200,200,900,600]);
metrics_matrix = [metrics_DS.RMSE, metrics_J0.RMSE, metrics_J45.RMSE, metrics_SE.RMSE;
                  metrics_DS.MAE,  metrics_J0.MAE,  metrics_J45.MAE,  metrics_SE.MAE;
                  metrics_DS.R2,   metrics_J0.R2,   metrics_J45.R2,   metrics_SE.R2];
bar(metrics_matrix');
set(gca, 'XTickLabel', {'DS', 'J0', 'J45', 'SE'});
legend({'RMSE', 'MAE', 'R²'}, 'Location', 'northwest');
ylabel('Value'); title('Performance Comparison of GPR Models');
grid on;
for i = 1:4
    for j = 1:3
        text(i, metrics_matrix(j,i), sprintf('%.3f', metrics_matrix(j,i)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 9, 'FontWeight', 'bold');
    end
end

%% 14. Bland-Altman plots for DS, J0, J45, SE
figure('Name', 'Bland-Altman Plots', 'NumberTitle', 'off', 'Position', [100,100,1200,900]);

% Calculate differences and means
diff_DS  = pred_DS  - Y_DS_test;
diff_J0  = pred_J0  - Y_J0_test;
diff_J45 = pred_J45 - Y_J45_test;
diff_SE  = pred_SE  - Y_SE_test;

mean_DS  = (Y_DS_test  + pred_DS) / 2;
mean_J0  = (Y_J0_test  + pred_J0) / 2;
mean_J45 = (Y_J45_test + pred_J45) / 2;
mean_SE  = (Y_SE_test  + pred_SE) / 2;

meanDiff_DS  = mean(diff_DS);
meanDiff_J0  = mean(diff_J0);
meanDiff_J45 = mean(diff_J45);
meanDiff_SE  = mean(diff_SE);

stdDiff_DS  = std(diff_DS);
stdDiff_J0  = std(diff_J0);
stdDiff_J45 = std(diff_J45);
stdDiff_SE  = std(diff_SE);

LoA_DS  = [meanDiff_DS  - 1.96*stdDiff_DS,  meanDiff_DS  + 1.96*stdDiff_DS];
LoA_J0  = [meanDiff_J0  - 1.96*stdDiff_J0,  meanDiff_J0  + 1.96*stdDiff_J0];
LoA_J45 = [meanDiff_J45 - 1.96*stdDiff_J45, meanDiff_J45 + 1.96*stdDiff_J45];
LoA_SE  = [meanDiff_SE  - 1.96*stdDiff_SE,  meanDiff_SE  + 1.96*stdDiff_SE];

% DS
subplot(2,2,1);
scatter(mean_DS, diff_DS, 20, 'filled', 'MarkerFaceAlpha', 0.6); hold on;
plot([min(mean_DS), max(mean_DS)], [meanDiff_DS, meanDiff_DS], 'k-', 'LineWidth', 1.5);
plot([min(mean_DS), max(mean_DS)], [LoA_DS(1), LoA_DS(1)], 'r--', 'LineWidth', 1.2);
plot([min(mean_DS), max(mean_DS)], [LoA_DS(2), LoA_DS(2)], 'r--', 'LineWidth', 1.2);
plot([min(mean_DS), max(mean_DS)], [0,0], 'k:', 'LineWidth', 0.8);
xlabel('(True DS + Predicted DS)/2'); ylabel('Predicted - True DS');
title(sprintf('DS (Mean diff=%.3f, LoA=[%.3f,%.3f])', meanDiff_DS, LoA_DS(1), LoA_DS(2))); grid on;

% J0
subplot(2,2,2);
scatter(mean_J0, diff_J0, 20, 'filled', 'MarkerFaceAlpha', 0.6); hold on;
plot([min(mean_J0), max(mean_J0)], [meanDiff_J0, meanDiff_J0], 'k-', 'LineWidth', 1.5);
plot([min(mean_J0), max(mean_J0)], [LoA_J0(1), LoA_J0(1)], 'r--', 'LineWidth', 1.2);
plot([min(mean_J0), max(mean_J0)], [LoA_J0(2), LoA_J0(2)], 'r--', 'LineWidth', 1.2);
plot([min(mean_J0), max(mean_J0)], [0,0], 'k:', 'LineWidth', 0.8);
xlabel('(True J0 + Predicted J0)/2'); ylabel('Predicted - True J0');
title(sprintf('J0 (Mean diff=%.3f, LoA=[%.3f,%.3f])', meanDiff_J0, LoA_J0(1), LoA_J0(2))); grid on;

% J45
subplot(2,2,3);
scatter(mean_J45, diff_J45, 20, 'filled', 'MarkerFaceAlpha', 0.6); hold on;
plot([min(mean_J45), max(mean_J45)], [meanDiff_J45, meanDiff_J45], 'k-', 'LineWidth', 1.5);
plot([min(mean_J45), max(mean_J45)], [LoA_J45(1), LoA_J45(1)], 'r--', 'LineWidth', 1.2);
plot([min(mean_J45), max(mean_J45)], [LoA_J45(2), LoA_J45(2)], 'r--', 'LineWidth', 1.2);
plot([min(mean_J45), max(mean_J45)], [0,0], 'k:', 'LineWidth', 0.8);
xlabel('(True J45 + Predicted J45)/2'); ylabel('Predicted - True J45');
title(sprintf('J45 (Mean diff=%.3f, LoA=[%.3f,%.3f])', meanDiff_J45, LoA_J45(1), LoA_J45(2))); grid on;

% SE
subplot(2,2,4);
scatter(mean_SE, diff_SE, 20, 'filled', 'MarkerFaceAlpha', 0.6); hold on;
plot([min(mean_SE), max(mean_SE)], [meanDiff_SE, meanDiff_SE], 'k-', 'LineWidth', 1.5);
plot([min(mean_SE), max(mean_SE)], [LoA_SE(1), LoA_SE(1)], 'r--', 'LineWidth', 1.2);
plot([min(mean_SE), max(mean_SE)], [LoA_SE(2), LoA_SE(2)], 'r--', 'LineWidth', 1.2);
plot([min(mean_SE), max(mean_SE)], [0,0], 'k:', 'LineWidth', 0.8);
xlabel('(True SE + Predicted SE)/2'); ylabel('Predicted - True SE');
title(sprintf('SE (Mean diff=%.3f, LoA=[%.3f,%.3f])', meanDiff_SE, LoA_SE(1), LoA_SE(2))); grid on;

sgtitle('Bland-Altman Agreement Assessment');

%% 15. Subgroup analysis by age and axial length
fprintf('\n========== Subgroup Analysis: Age and AL ==========\n');
age_groups = {'Age ≤6', 'Age >6'};
age_idx    = {age_test <= 6, age_test > 6};

AL_groups  = {'AL <22mm', '22-24mm', '>24mm'};
AL_idx     = {AL_test < 22, AL_test >= 22 & AL_test <= 24, AL_test > 24};

targets   = {'DS', 'J0', 'J45', 'SE'};
y_tests   = {Y_DS_test, Y_J0_test, Y_J45_test, Y_SE_test};
y_preds   = {pred_DS, pred_J0, pred_J45, pred_SE};

fprintf('%-6s %-12s %6s %8s %8s\n', 'Target', 'Subgroup', 'N', 'RMSE', 'R²');
fprintf('---------------------------------------------------\n');
for t = 1:4
    for a = 1:2
        idx_a = age_idx{a};
        if sum(idx_a) > 0
            yt = y_tests{t}(idx_a); yp = y_preds{t}(idx_a);
            rmse_val = sqrt(mean((yt-yp).^2));
            r2_val = 1 - sum((yt-yp).^2)/sum((yt-mean(yt)).^2);
            fprintf('%-6s %-12s %6d %8.4f %8.4f\n', targets{t}, age_groups{a}, sum(idx_a), rmse_val, r2_val);
        else
            fprintf('%-6s %-12s %6d %8s %8s\n', targets{t}, age_groups{a}, 0, 'N/A', 'N/A');
        end
    end
    for al = 1:3
        idx_al = AL_idx{al};
        if sum(idx_al) > 0
            yt = y_tests{t}(idx_al); yp = y_preds{t}(idx_al);
            rmse_val = sqrt(mean((yt-yp).^2));
            r2_val = 1 - sum((yt-yp).^2)/sum((yt-mean(yt)).^2);
            fprintf('%-6s %-12s %6d %8.4f %8.4f\n', targets{t}, AL_groups{al}, sum(idx_al), rmse_val, r2_val);
        else
            fprintf('%-6s %-12s %6d %8s %8s\n', targets{t}, AL_groups{al}, 0, 'N/A', 'N/A');
        end
    end
    fprintf('---------------------------------------------------\n');
end

%% 16. Ablation study: remove NEV
fprintf('\n========== Ablation Study: Removing NEV ==========\n');
X_noNEV = [Age, AL, KST, K1K2_sum];  % without NEV
X_train_no = X_noNEV(idx(1:nTrain), :);
X_test_no  = X_noNEV(idx(nTrain+1:end), :);

% Standardize without NEV
[X_train_no_norm, mu_no, sigma_no] = zscore(X_train_no);
X_test_no_norm = (X_test_no - mu_no) ./ sigma_no;

% Select kernel scale for each model without NEV (quick CV)
cv_no = zeros(length(sigmaValues),4);
for i = 1:length(sigmaValues)
    rng(42);
    cv_no(i,1) = kfoldLoss(fitrgp(X_train_no_norm, Y_DS_train, 'KernelFunction','squaredexponential',...
        'KernelParameters',[sigmaValues(i);1],'Standardize',false,'CrossVal','on','KFold',5));
    cv_no(i,2) = kfoldLoss(fitrgp(X_train_no_norm, Y_J0_train, 'KernelFunction','squaredexponential',...
        'KernelParameters',[sigmaValues(i);1],'Standardize',false,'CrossVal','on','KFold',5));
    cv_no(i,3) = kfoldLoss(fitrgp(X_train_no_norm, Y_J45_train, 'KernelFunction','squaredexponential',...
        'KernelParameters',[sigmaValues(i);1],'Standardize',false,'CrossVal','on','KFold',5));
    cv_no(i,4) = kfoldLoss(fitrgp(X_train_no_norm, Y_SE_train, 'KernelFunction','squaredexponential',...
        'KernelParameters',[sigmaValues(i);1],'Standardize',false,'CrossVal','on','KFold',5));
end
[~, best_no] = min(cv_no);
bestSigma_no = sigmaValues(best_no);

% Train final models without NEV
rng(42); gpr_DS_no = fitrgp(X_train_no_norm, Y_DS_train, 'KernelFunction','squaredexponential',...
    'KernelParameters',[bestSigma_no(1);1],'Standardize',false,'OptimizeHyperparameters','auto',...
    'HyperparameterOptimizationOptions',struct('MaxObjectiveEvaluations',15,'Verbose',0));
rng(42); gpr_J0_no = fitrgp(X_train_no_norm, Y_J0_train, 'KernelFunction','squaredexponential',...
    'KernelParameters',[bestSigma_no(2);1],'Standardize',false,'OptimizeHyperparameters','auto',...
    'HyperparameterOptimizationOptions',struct('MaxObjectiveEvaluations',15,'Verbose',0));
rng(42); gpr_J45_no = fitrgp(X_train_no_norm, Y_J45_train, 'KernelFunction','squaredexponential',...
    'KernelParameters',[bestSigma_no(3);1],'Standardize',false,'OptimizeHyperparameters','auto',...
    'HyperparameterOptimizationOptions',struct('MaxObjectiveEvaluations',15,'Verbose',0));
rng(42); gpr_SE_no = fitrgp(X_train_no_norm, Y_SE_train, 'KernelFunction','squaredexponential',...
    'KernelParameters',[bestSigma_no(4);1],'Standardize',false,'OptimizeHyperparameters','auto',...
    'HyperparameterOptimizationOptions',struct('MaxObjectiveEvaluations',15,'Verbose',0));

pred_DS_no  = predict(gpr_DS_no, X_test_no_norm);
pred_J0_no  = predict(gpr_J0_no, X_test_no_norm);
pred_J45_no = predict(gpr_J45_no, X_test_no_norm);
pred_SE_no  = predict(gpr_SE_no, X_test_no_norm);

metrics_DS_no  = calcMetrics(Y_DS_test, pred_DS_no);
metrics_J0_no  = calcMetrics(Y_J0_test, pred_J0_no);
metrics_J45_no = calcMetrics(Y_J45_test, pred_J45_no);
metrics_SE_no  = calcMetrics(Y_SE_test, pred_SE_no);

fprintf('Model | Baseline RMSE | RMSE w/o NEV | ΔRMSE | Baseline R² | R² w/o NEV | ΔR²\n');
fprintf('DS    | %.4f         | %.4f         | %.4f | %.4f       | %.4f       | %.4f\n', ...
    metrics_DS.RMSE, metrics_DS_no.RMSE, metrics_DS.RMSE-metrics_DS_no.RMSE, metrics_DS.R2, metrics_DS_no.R2, metrics_DS_no.R2-metrics_DS.R2);
fprintf('J0    | %.4f         | %.4f         | %.4f | %.4f       | %.4f       | %.4f\n', ...
    metrics_J0.RMSE, metrics_J0_no.RMSE, metrics_J0.RMSE-metrics_J0_no.RMSE, metrics_J0.R2, metrics_J0_no.R2, metrics_J0_no.R2-metrics_J0.R2);
fprintf('J45   | %.4f         | %.4f         | %.4f | %.4f       | %.4f       | %.4f\n', ...
    metrics_J45.RMSE, metrics_J45_no.RMSE, metrics_J45.RMSE-metrics_J45_no.RMSE, metrics_J45.R2, metrics_J45_no.R2, metrics_J45_no.R2-metrics_J45.R2);
fprintf('SE    | %.4f         | %.4f         | %.4f | %.4f       | %.4f       | %.4f\n', ...
    metrics_SE.RMSE, metrics_SE_no.RMSE, metrics_SE.RMSE-metrics_SE_no.RMSE, metrics_SE.R2, metrics_SE_no.R2, metrics_SE_no.R2-metrics_SE.R2);

fprintf('\nAll visualizations generated. Please check the figure windows.\n');