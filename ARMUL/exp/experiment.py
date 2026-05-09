"""Experiment containers for Section 4.1 synthetic and HAR runs."""
import numpy as np
import torch
import copy
# import sys
# sys.path.append('/content/drive/MyDrive/Colab Notebooks/ARMUL')
from ..ARMUL import ARMUL, Baselines
from ..preprocessing import load, split
from scipy.spatial import distance
class experiment_synthetic: # for synthetic data experiments
    """Generate and run synthetic relatedness experiments."""
    def __init__(self,  n = 100, m = 50, d = 50):
        """Initialize the object state and experiment configuration."""
        self.n, self.m, self.d = n, m, d

    def getsamples(self, setting, t, LOOut, remove_class, remove_idx, LTOut = False, K = 3, signal_norm = 2, sigma = 1, delta = 0.1, epsilon = 0, norm_outliers = 2, seed = 1000):
        """Generate synthetic multitask samples for a relatedness setting."""
        assert setting == 'vanilla' or setting == 'clustered' or setting == 'lowrank'
        assert K <= self.d

        self.setting, self.K, self.seed = setting, K, seed
        np.random.seed(seed)
        data_X, data_y = [], []
        data_X_val, data_y_val = [], []
        data_X_test, data_y_test = [], []
        Theta = np.zeros((self.d, self.m))

        if setting == 'vanilla':
            Theta[0, :] = signal_norm
        elif setting == 'clustered':
            r = int(self.m / K)
            for k in range(K):
                if k < K - 1:
                    Theta[k, (k * r):(k * r + r)] = signal_norm
                else:
                    Theta[k, (k * r):self.m] = signal_norm
        elif setting == 'lowrank':
            for j in range(self.m):
                z_j = np.random.randn(K)
                Theta[0:K, j] = signal_norm * z_j / np.linalg.norm(z_j)

        S_outliers = np.random.choice(self.m, size = int(self.m * epsilon), replace = False)
        S = np.delete(np.array(range(self.m)), S_outliers)
        S_outliers = set(S_outliers)
        S = set(S)

        for j in range(self.m):
            # get coefficient vectors
            delta_j = np.random.randn(self.d)
            if j in S_outliers: # outlier tasks
                # random vector
                Theta[:, j] = norm_outliers * delta_j / np.linalg.norm(delta_j)
            else: # non-outliers
                # add perturbation
                Theta[:, j] = Theta[:, j] + delta * delta_j / np.linalg.norm(delta_j)

            # generate X and y
            X_j = np.random.randn(self.n, self.d)
            data_X.append(X_j[:-t])
            data_X_val.append(X_j[-t:])
            y_j = ((X_j @ Theta[:, j].reshape(-1, 1)).reshape(-1,) + sigma * np.random.randn(self.n))
            data_y.append(y_j[:-t])
            data_y_val.append(y_j[-t:])
            X_j_test = np.random.randn(t, self.d)
            data_X_test.append(X_j_test)
            y_j_test = ((X_j_test @ Theta[:, j].reshape(-1, 1)).reshape(-1,) + sigma * np.random.randn(t))
            data_y_test.append(y_j_test)
        self.data_train = [data_X, data_y]
        self.data_test = [data_X_test, data_y_test]
        if (LOOut):
            remove_dict = dict()
            for i in range(self.m):
                remove_dict[i] = []
            for i in range(len(remove_class)):
                remove_dict[remove_class[i].item()].append(remove_idx[i].item())
            for i in range(self.m):
                self.data_train[0][i] = np.delete(self.data_train[0][i], remove_dict[i], axis = 0)
                self.data_train[1][i] = np.delete(self.data_train[1][i], remove_dict[i], axis = 0)
            # self.remove_data = [self.data_train[0][remove_class][remove_idx], self.data_train[1][remove_class][remove_idx]]
            # self.data_train[0][remove_class] = np.delete(self.data_train[0][remove_class], remove_idx, axis = 0)
            # self.data_train[1][remove_class] = np.delete(self.data_train[1][remove_class], remove_idx, axis = 0)
        if (LTOut):
            self.data_train[0].pop(remove_class)
            self.data_train[1].pop(remove_class)
            Theta = np.delete(Theta, remove_class, axis = -1)
            S = []
            S_outliers = []
        self.data_valid = [data_X_val, data_y_val]
        self.Theta = Theta
        self.S = S
        self.Sc = S_outliers

    def run(self, lbd_list, n_fold = 5, eta = 0.05, T = 100, standardization = True):
        # ARMUL
        """Run the configured experiment or model training routine."""
        mtl = ARMUL(link = 'linear', n_class = 1, penalty = 'ridge')
        mtl.cv(self.data_train, lbd_list = lbd_list, model = self.setting, n_fold = n_fold, K = self.K, eta_global = eta, eta_local = eta, eta_B = eta, eta_Z = eta, T_global = T, seed = self.seed, intercept = False, standardization=standardization)
        Theta_hat = mtl.models[self.setting][:, :, 0].T
        self.models = mtl.models
        self.lbd = mtl.lbd_cv
        self.X = mtl.X
        self.y = mtl.y
        self.d_out = mtl.d_out
        self.N = mtl.N
        self.X_means, self.X_stds, self.y_mean, self.y_std = mtl.X_means, mtl.X_stds, mtl.y_mean, mtl.y_std

        # baselines
        # baseline = Baselines(link = 'linear', n_class = 1)

        # # STL
        # baseline.STL_train(self.data, eta = eta, T = T, intercept = False)
        # Theta_hat_STL = baseline.models['STL'][:, :, 0].T
        # # DP
        # baseline.DP_train(self.data, eta = eta, T = T, intercept = False)
        # Theta_hat_DP = baseline.models['DP'][:, :, 0].T

        # # baseline (clustered or lowrank)
        # if self.setting == 'clustered':
        #     baseline.clustered_train(self.data, K = self.K, eta_B = eta, T = T, intercept = False)
        #     Theta_hat_base = baseline.models[self.setting][:, :, 0].T
        # elif self.setting == 'lowrank':
        #     baseline.lowrank_train(self.data, K = self.K, eta_B = eta, eta_Z = eta, T = T, intercept = False)
        #     Theta_hat_base = baseline.models[self.setting][:, :, 0].T

        self.err, self.err_S = dict(), dict()

        err_ARMUL, err_STL, err_DP, err_base = [], [], [], []
        for j in range(self.m):
            err_ARMUL.append( np.linalg.norm((Theta_hat - self.Theta)[:, j]) )
            # err_STL.append( np.linalg.norm((Theta_hat_STL - self.Theta)[:, j]) )
            # err_DP.append( np.linalg.norm((Theta_hat_DP - self.Theta)[:, j]) )
            # if self.setting == 'clustered' or self.setting == 'lowrank':
            #     err_base.append( np.linalg.norm((Theta_hat_base - self.Theta)[:, j]) )

        self.err['ARMUL'] = err_ARMUL
        # self.err['STL'] = err_STL
        # self.err['DP'] = err_DP
        # self.err['baseline'] = err_base

        self.err_S['ARMUL'] = [err_ARMUL[j] for j in self.S]
        # self.err_S['STL'] = [err_STL[j] for j in self.S]
        # self.err_S['DP'] = [err_DP[j] for j in self.S]
        # if self.setting == 'clustered' or self.setting == 'lowrank':
        #     self.err_S['baseline'] = [err_base[j] for j in self.S]
        # else:
        #     self.err_S['baseline'] = []


def random_flip(dataset, seed, ratio):
    """Flip a fraction of binary labels in each task."""
    m = len(dataset[0])
    np.random.seed(seed)
    flipped_indices = []
    running_sum = 0
    for i in range(m):
        size_i = dataset[1][i].shape[0]
        flipped_indices.append(np.random.permutation(size_i)[:int(size_i*ratio)])
        dataset[1][i][flipped_indices[-1]] = 1 - dataset[1][i][flipped_indices[-1]]
        flipped_indices[-1] += running_sum
        running_sum += size_i
    return dataset, np.concatenate(flipped_indices)


def LeaveOneOut(dataset, LOO_class, idx):
    """Remove one training example from a selected task."""
    dataset[0][LOO_class] = np.delete(dataset[0][LOO_class], idx)
    dataset[1][LOO_class] = np.delete(dataset[1][LOO_class], idx)
    return dataset
def jaccard(a,b):
    """Compute the Jaccard overlap between two collections."""
    seta = set(a)
    setb = set(b)
    return len(seta.intersection(setb)) / len(setb)
class experiment_real: # for real data experiments
    """Load and run HAR participant-level multitask experiments."""
    def __init__(self, dataset, PCs, path, LTO_remove =None, remove=False, prop = None, seed = 1000, LOO_class = -1, LOO_idx = 0):
        """Initialize the object state and experiment configuration."""
        [data_raw, self.link, self.n_class] = load(dataset, path, PCs = PCs)
        [self.data_train, self.data_valid, self.data_test] = split(data = data_raw, prop = prop, seed = seed)
        if (LOO_class >= 0):
            self.data_train = LeaveOneOut(self.data_train, LOO_class, LOO_idx)
        self.data_train, flipped = random_flip(self.data_train, seed, 0)
        print(flipped.shape)
        self.seed = seed
        if LTO_remove is not None:
            self.data_train[0].pop(LTO_remove)
            self.data_train[1].pop(LTO_remove)
            self.data_valid[0].pop(LTO_remove)
            self.data_valid[1].pop(LTO_remove)
            self.data_test[0].pop(LTO_remove)
            self.data_test[1].pop(LTO_remove)
        if remove:
            n_list = np.array( [self.data_train[0][j].shape[0] for j in range(30)] ) # list of sample sizes
            influence_score = torch.load(f"ARMUL/results/real_vanilla/{seed}/norm.pt").max(dim=-1)[0].squeeze()
            # Get the indices of the top 10% influence scores
            remove_idx = torch.randperm(len(influence_score))[:400]# torch.argsort(influence_score)[:400].numpy()
            print(sorted(remove_idx)[:100])

            # Make a deep copy of the training data
            tmp_train = copy.deepcopy(self.data_train)
            # Compute the cumulative sum to determine class boundaries
            cumsum = np.cumsum(n_list)
            # Initialize a list to hold indices to delete for each class
            indices_to_delete = [[] for _ in range(len(n_list))]
            print(len(indices_to_delete))
            # Map the flattened indices to class indices and within-class indices
            for idx in remove_idx:
                # Determine the class index
                class_idx = np.searchsorted(cumsum, idx, side='right')

                # Compute the index within the class
                if class_idx == 0:
                    class_sample_idx = idx
                else:
                    class_sample_idx = idx - cumsum[class_idx - 1]

                # Append the within-class index to the list for that class
                indices_to_delete[class_idx].append(class_sample_idx)
            # Delete the specified indices from each class
            for class_idx in range(len(n_list)):
                if indices_to_delete[class_idx]:
                    tmp_train[0][class_idx] = np.delete(tmp_train[0][class_idx], indices_to_delete[class_idx], axis=0)
                    tmp_train[1][class_idx] = np.delete(tmp_train[1][class_idx], indices_to_delete[class_idx], axis=0)
            self.data_train = tmp_train

    def run(self, lbd_factors = None, model = 'vanilla', n_fold = 5, K = 2, eta_global = 0.01, eta_local = 0.01, eta_B = 0.01, eta_Z = 0.01, T_global = 1000, T_local = 1, T_B = 1, T_Z = 1, intercept = True, penalty = 'ridge', seed = None, standardization = True):
        # new method
        """Run the configured experiment or model training routine."""
        if seed is None:
            seed = self.seed
        np.random.seed(seed)

        mtl = ARMUL(link = self.link, n_class = self.n_class, penalty = penalty)

        # list of lambda-configurations
        if lbd_factors is None:
            L = 20
            lbd_factors = [(i / L) for i in range(1, L + 1)]

        d = self.data_train[0][0].shape[1]
        n_list = np.array([len(l) for l in self.data_train[0]])
        ratios = np.sqrt(d / n_list)
        lbd_list = [factor * ratios for factor in lbd_factors]

        # cross validation
        mtl.cv(self.data_train, lbd_list = lbd_list, model = model, n_fold = n_fold, K = K, eta_global = eta_global, eta_local = eta_local, eta_B = eta_B, eta_Z = eta_Z, T_global = T_global, T_local = T_local, T_B = T_B, T_Z = T_Z, seed = self.seed, standardization = standardization, intercept = intercept)
        self.lbd_list = mtl.lbd_list # list of all lambda's
        self.lbd_cv = mtl.lbd_cv # optimal lambda
        self.errors_cv = mtl.errors_cv # CV errors
        self.X, self.y, self.X_means, self.X_stds, self.models, self.lbd = mtl.X, mtl.y, mtl.X_means, mtl.X_stds, mtl.models, mtl.lbd_cv
        self.d_out = mtl.d_out
        self.N = mtl.N
        # OOS evaluation
        self.results = mtl.evaluate(self.data_test, model = model)


    def run_baseline(self, model = 'DP', n_fold = 5, intercept = False, K_list = [2], eta = 0.01, eta_B = 0.01, T = 100, T_B = 1, T_Z = 1, eta_Z = 0.01, seed = None, standardization = True):
        # baseline
        """Run baseline training and evaluation."""
        if seed is None:
            seed = self.seed
        np.random.seed(seed)

        # training
        baseline = Baselines(link = self.link, n_class = self.n_class)
        if model == 'DP':
            baseline.DP_train(self.data_train, eta = eta, T = T, standardization = standardization, intercept = intercept)
            self.errors_cv_baseline = None
        if model == 'STL':
            baseline.STL_train(self.data_train, eta = eta, T = T, standardization = standardization, intercept = intercept)
            self.errors_cv_baseline = None
        if model == 'clustered' or model == 'lowrank':
            # cross validation
            baseline.cv(self.data_train, K_list = K_list, model = model, n_fold = n_fold, eta = eta, eta_B = eta_B, T = T, T_B = T_B, T_Z = T_Z, eta_Z = eta_Z, seed = seed, standardization = standardization, intercept = intercept)
            self.errors_cv_baseline = baseline.errors_cv # CV errors

        # OOS evaluation
        self.results_baseline = baseline.evaluate(self.data_test, model = model)

