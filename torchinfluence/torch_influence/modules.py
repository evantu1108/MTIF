import logging
from typing import Callable, Optional, List, Dict, Any, Tuple
import time
import numpy as np
import scipy.sparse.linalg as L
import torch
from .projection import random_project
from torch import nn
from torch.utils import data
import gc
import sys
from torchinfluence.torch_influence.base import BaseInfluenceModule, BaseObjective
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from functorch import make_functional_with_buffers, vmap, grad
import matplotlib.pyplot as plt
DEFAULT_PROJECTOR_KWARGS = {
    "proj_dim": 1024,
    "proj_max_batch_size": 32,
    "proj_seed": 0,
    "use_half_precision": False,
}
class AutogradInfluenceModule(BaseInfluenceModule):
    r"""An influence module that computes inverse-Hessian vector products
    by directly forming and inverting the risk Hessian matrix using :mod:`torch.autograd`
    utilities.

    Args:
        model: the model of interest.
        objective: an implementation of :class:`BaseObjective`.
        train_loader: a training dataset loader.
        test_loader: a test dataset loader.
        device: the device on which operations are performed.
        damp: the damping strength :math:`\lambda`. Influence functions assume that the
            risk Hessian :math:`\mathbf{H}` is positive definite, which often fails to
            hold for neural networks. Hence, a damped risk Hessian :math:`\mathbf{H} + \lambda\mathbf{I}`
            is used instead, for some sufficiently large :math:`\lambda > 0` and
            identity matrix :math:`\mathbf{I}`.
        check_eigvals: if ``True``, this initializer checks that the damped risk Hessian
            is positive definite, and raises a :mod:`ValueError` if it is not. Otherwise,
            no check is performed.

    Warnings:
        This module scales poorly with the number of model parameters :math:`d`. In
        general, computing the Hessian matrix takes :math:`\mathcal{O}(nd^2)` time and
        inverting it takes :math:`\mathcal{O}(d^3)` time, where :math:`n` is the size
        of the training dataset.
    """

    def __init__(
            self,
            model: nn.Module,
            objective: BaseObjective,
            train_loader: Dict[str, data.DataLoader],
            test_loader: Dict[str, data.DataLoader],
            device: torch.device,
            damp: float,
            tns: List[str],
            check_eigvals: bool = False
    ):
        super().__init__(
            model=model,
            objective=objective,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
        )
        self.tns = tns
        self.damp = damp
        # self.encoder_shape = sum(p.numel() for p in self.model.encoder.parameters())
        # self.decoder_shape = sum(p.numel() for p in self.model.decoders[self.tns[0]].parameters()) # all 
        params = self._model_make_functional()
        flat_params = self._flatten_params_like(params)

        d = flat_params.shape[0]
        hess = 0.0

        for tn in self.tns:
            self.objective.settn(tn)
            print(f"we are now at {tn}")
            for batch, batch_size in self._loader_wrapper(tn=tn, train=True):
                def f(theta_):
                    self._model_reinsert_params(self._reshape_like_params(theta_))
                    return self.objective.train_loss(self.model, theta_, batch)
                hess_batch = torch.autograd.functional.hessian(f, flat_params).detach()
                hess = hess + hess_batch * batch_size
            
            torch.cuda.empty_cache()
            gc.collect()
        torch.save(hess, f'hessian.pt')
        # hess_before = hess.clone()
        # for i in range(len(self.tns)):
        #     hess[i*self.decoder_shape:(i+1)*self.decoder_shape, -self.encoder_shape:] = 0
        #     hess[-self.encoder_shape:, i*self.decoder_shape:(i+1)*self.decoder_shape] = 0
        # print(hess)
        # print('difference between hess and hess_before:', torch.norm(hess-hess_before))
        with torch.no_grad():
            self._model_reinsert_params(self._reshape_like_params(flat_params), register=True)
            print(f"total number of training samples: {sum([len(train_loader.dataset) for train_loader in self.train_loaders.values()])}")
            hess = hess / sum([len(train_loader.dataset) for train_loader in self.train_loaders.values()])
            torch.save(hess, f'hessian_true_.pt')
            hess = hess + damp * torch.eye(d, device=hess.device)
            
            if check_eigvals:
                eigvals = np.linalg.eigvalsh(hess.cpu().numpy())
                print("hessian min eigval %f", np.min(eigvals).item())
                print("hessian max eigval %f", np.max(eigvals).item())
                if np.min(eigvals).item() < 0:
                    hess = hess + (-np.min(eigvals).item() + 1e-6) * torch.eye(d, device=hess.device)
                eigvals = np.linalg.eigvalsh(hess.cpu().numpy())
                print("hessian min eigval %f", np.min(eigvals).item())
                print("hessian max eigval %f", np.max(eigvals).item())
                if not bool(np.all(eigvals >= 0)):
                    raise ValueError()
            self.inverse_hess = torch.inverse(hess)
            # print("inversion accuracy:", self.inverse_hess @ hess)
        
    def inverse_hvp(self, vec):
        return self.inverse_hess @ vec


class CGInfluenceModule(BaseInfluenceModule):
    r"""An influence module that computes inverse-Hessian vector products
    using the method of (truncated) Conjugate Gradients (CG).

    This module relies :func:`scipy.sparse.linalg.cg()` to perform CG.

    Args:
        model: the model of interest.
        objective: an implementation of :class:`BaseObjective`.
        train_loader: a training dataset loader.
        test_loader: a test dataset loader.
        device: the device on which operations are performed.
        damp: the damping strength :math:`\lambda`. Influence functions assume that the
            risk Hessian :math:`\mathbf{H}` is positive-definite, which often fails to
            hold for neural networks. Hence, a damped risk Hessian :math:`\mathbf{H} + \lambda\mathbf{I}`
            is used instead, for some sufficiently large :math:`\lambda > 0` and
            identity matrix :math:`\mathbf{I}`.
        gnh: if ``True``, the risk Hessian :math:`\mathbf{H}` is approximated with
            the Gauss-Newton Hessian, which is positive semi-definite.
            Otherwise, the risk Hessian is used.
        **kwargs: keyword arguments which are passed into the "Other Parameters" of
            :func:`scipy.sparse.linalg.cg()`.
    """

    def __init__(
            self,
            model: nn.Module,
            objective: BaseObjective,
            train_loader: data.DataLoader,
            test_loader: data.DataLoader,
            device: torch.device,
            damp: float,
            tns: List[str],
            gnh: bool = False,
            **kwargs
    ):
        super().__init__(
            model=model,
            objective=objective,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
        )
        self.tns = tns
        self.damp = damp
        self.gnh = gnh
        self.cg_kwargs = kwargs

    def inverse_hvp(self, vec):
        params = self._model_make_functional()
        flat_params = self._flatten_params_like(params)

        def hvp_fn(v):
            v = torch.tensor(v, requires_grad=False, device=self.device, dtype=vec.dtype)
            hvp = 0.0
            for tn in self.tns:
                self.objective.settn(tn)
                
                for batch, batch_size in self._loader_wrapper(tn=tn, train=True):
                    hvp_batch = self._hvp_at_batch(batch, flat_params, vec=v, gnh=self.gnh)
                    hvp = hvp + hvp_batch.detach() * batch_size
            hvp = hvp / sum([len(train_loader.dataset) for train_loader in self.train_loaders.values()])
            hvp = hvp + self.damp * v
            return hvp.cpu().numpy()

        d = vec.shape[0]
        linop = L.LinearOperator((d, d), matvec=hvp_fn)
        ihvp = L.cg(A=linop, b=vec.cpu().numpy(),maxiter=150, **self.cg_kwargs)[0]
        print(np.linalg.norm(linop.dot(ihvp)-vec.cpu().numpy()), np.linalg.norm(vec.cpu().numpy()))
        with torch.no_grad():
            self._model_reinsert_params(self._reshape_like_params(flat_params), register=True)

        return torch.tensor(ihvp, device=self.device)


class LiSSAInfluenceModule(BaseInfluenceModule):
    r"""An influence module that computes inverse-Hessian vector products
    using the Linear time Stochastic Second-Order Algorithm (LiSSA).

    At a high level, LiSSA estimates an inverse-Hessian vector product
    by using truncated Neumann iterations:

    .. math::
        \mathbf{H}^{-1}\mathbf{v} \approx \frac{1}{R}\sum\limits_{r = 1}^R
        \left(\sigma^{-1}\sum_{t = 1}^{T}(\mathbf{I} - \sigma^{-1}\mathbf{H}_{r, t})^t\mathbf{v}\right)

    Here, :math:`\mathbf{H}` is the risk Hessian matrix and :math:`\mathbf{H}_{r, t}` are
    loss Hessian matrices over batches of training data drawn randomly with replacement.
    """

    def __init__(
            self,
            model: nn.Module,
            objective: BaseObjective,
            train_loader: data.DataLoader,
            test_loader: data.DataLoader,
            device: torch.device,
            damp: float,
            repeat: int,
            depth: int,
            scale: float,
            batch_size: int,
            tns: List[str],
            gnh: bool = False,
            explicit: bool = False,
            enable_monitoring: bool = True,
            convergence_tol: float = 1e-5,
            max_scale_tries: int = 5
    ):
        super().__init__(
            model=model,
            objective=objective,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
        )

        self.damp = damp
        self.gnh = gnh
        self.repeat = repeat
        self.depth = depth
        self.scale = scale
        self.tns = tns
        self.batch_size = batch_size
        self.num_tasks = len(tns)
        self.explicit = explicit
        
        # Add missing attributes
        self.enable_monitoring = enable_monitoring
        self.convergence_tol = convergence_tol
        self.max_scale_tries = max_scale_tries
        self.convergence_history = []
        self.scale_history = []
        self.hessian = None

    def _estimate_max_eigenvalue(self, num_power_iter: int = 10) -> float:
        """Estimate largest eigenvalue of Hessian using power iteration."""
        params = self._model_make_functional()
        flat_params = self._flatten_params_like(params)
        
        # Initialize random vector
        v = torch.randn_like(flat_params)
        v = v / torch.norm(v)
        
        # Power iteration
        for _ in range(num_power_iter):
            # Get a random batch
            batches, _ = next(self._joint_loader_wrapper(train=True))
            v_next = self._hvp_at_batch(batches, flat_params, v, self.gnh, explicit=False)
            v_next_norm = torch.norm(v_next)
            if v_next_norm > 0:
                v = v_next / v_next_norm
            
        self._model_reinsert_params(self._reshape_like_params(flat_params), register=True)
        return v_next_norm.item()

    def _adjust_scale(self, vec: torch.Tensor, flat_params: torch.Tensor) -> float:
        """Adjust scale parameter to ensure convergence."""
        scale = self.scale
        
        for i in range(self.max_scale_tries):
            # Get a random batch
            try:
                batches, _ = next(self._joint_loader_wrapper(train=True))
                hvp = self._hvp_at_batch(batches, flat_params, vec, self.gnh, explicit=False)
                max_eigenval = torch.norm(hvp) / torch.norm(vec)
                
                if max_eigenval < scale:
                    if i > 0:  # Only log if we had to adjust
                        print(f"Adjusted scale to {scale} (max eigenvalue: {max_eigenval:.3f})")
                    break
                    
                scale *= 2
                self.scale_history.append(scale)
                
            except Exception as e:
                print(f"Warning: Error in scale adjustment iteration {i}: {str(e)}")
                break
                
        return scale

    def _log_convergence(self, iteration: int, error: float) -> None:
        """Log convergence information."""
        if self.enable_monitoring:
            self.convergence_history.append({
                'iteration': iteration,
                'error': error,
                'scale': self.scale
            })

    def inverse_hvp(self, vec: torch.Tensor) -> torch.Tensor:
        """Compute inverse-Hessian vector product using LiSSA."""
        params = self._model_make_functional()
        flat_params = self._flatten_params_like(params)
        
        # Adjust scale if needed
        scale = self._adjust_scale(vec, flat_params)
        print(f"Using scale: {scale}")
        
        ihvp = torch.zeros_like(vec)
        
        try:
            for r in range(self.repeat):
                h_est = vec.clone()
                prev_h_est = None
                
                for t, (batches, size) in enumerate(self._joint_loader_wrapper(
                    sample_n_batches=self.depth, train=True
                )):
                    # Compute HVP
                    hvp_batch = self._hvp_at_batch(batches, flat_params, h_est, self.gnh, explicit=self.explicit)
                    hvp_batch = hvp_batch + self.damp * h_est
                    
                    # Update estimate
                    h_est = vec + h_est - hvp_batch / scale
                    
                    # Monitor convergence
                    if prev_h_est is not None and self.enable_monitoring:
                        rel_error = torch.norm(h_est - prev_h_est) / (torch.norm(h_est) + 1e-6)
                        self._log_convergence(t + r * self.depth, rel_error.item())
                        
                        if rel_error < self.convergence_tol:
                            print(f"Converged at iteration {t + r * self.depth}")
                            break
                    
                    prev_h_est = h_est.clone()
                    
                ihvp = ihvp + h_est / scale
                
        except Exception as e:
            print(f"Error in LiSSA computation: {str(e)}")
            raise
            
        finally:
            # Clean up
            self._model_reinsert_params(self._reshape_like_params(flat_params), register=True)
            
        return ihvp / self.repeat

    def get_convergence_info(self) -> Dict:
        """Return convergence monitoring information."""
        if not self.enable_monitoring:
            return {}
            
        return {
            'convergence_history': self.convergence_history,
            'scale_history': self.scale_history,
            'final_scale': self.scale
        }


class TrakInfluenceModule(BaseInfluenceModule):
    """Implementation of the TRAK (TracIn Approximations with Kernels) attribution method.
    
    TRAK uses random projections to efficiently compute influence scores between training and test data.
    The method estimates the influence of training examples on test examples by measuring gradient 
    similarity in a projected space.
    
    Args:
        model: Base model architecture
        objective: Implementation of BaseObjective
        train_loader: Training dataset loader dict
        test_loader: Test dataset loader dict
        device: Computation device
        tns: List of task names
        checkpoint_path: Path to model checkpoint
        proj_dim: Dimension of random projection (default: 512)
        seed: Random seed for projections (default: 42)
        layer_names: Optional list of layer names to compute gradients for
        regularization: Regularization term added before matrix inversion (default: 1e-5)
        normalize_grads: Whether to normalize gradients (default: True)
    """
    
    def __init__(
        self,
        model: nn.Module,
        objective: BaseObjective,
        train_loader: Dict[str, DataLoader],
        test_loader: Dict[str, DataLoader],
        device: torch.device,
        tns: List[str],
        load_checkpoints: Callable = None,
        num_checkpoints: int = 1,
        proj_dim: int = 512,
        seed: int = 42,
        layer_names: Optional[List[str]] = None,
        regularization: float = 1e-7,
        normalize_grads: bool = True,
        projector_kwargs: Optional[Dict[str, Any]] = None
    ):
        """Initialize Trak influence module."""
        super().__init__(
            model=model,
            objective=objective,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device
        )
        self.projector_kwargs = DEFAULT_PROJECTOR_KWARGS
        if projector_kwargs is not None:
            self.projector_kwargs.update(projector_kwargs)
        self.tns = tns
        self.load_checkpoints = load_checkpoints
        self.num_checkpoints = num_checkpoints
        self.proj_dim = proj_dim
        self.layer_names = layer_names
        self.normalize_grads = normalize_grads
        self.regularization = regularization
        self.projector_kwargs['proj_dim'] = proj_dim
        # Set random seed
        self.rng = np.random.RandomState(seed)
        torch.manual_seed(seed)
        
        # Get parameter size for projections
        if layer_names is None:
            self.param_size = sum(p.numel() for p in model.parameters() if p.requires_grad)
        else:
            self.param_size = sum(
                p.numel() for n, p in model.named_parameters() 
                if any(ln in n for ln in layer_names) and p.requires_grad
            )
        
        # Calculate normalization scalar
        self.norm_scaler = self.param_size ** 0.5
            
        # Cache for projections, Q values, and matrix inversions
        self._projection_cache = {}
        self.inv_matrices = {}
        self.cached_Q = {}
        self.is_cached = {tn: False for tn in tns}
        
        # # Load checkpoint
        # self._load_checkpoint()

    def _load_checkpoint(self,  idx):
        """Load the model checkpoint."""
        try:
            return self.load_checkpoints(idx)
        except Exception as e:
            print(f"Warning: Failed to load checkpoint: {e}")

    def _generate_projector(self, batch_size: int) -> torch.Tensor: 
        """Generate random projection matrix.
        
        Args:
            batch_size: Batch size
            
        Returns:
            Random projection matrix
        """
        key = f"{batch_size}"
        
        if key not in self._projection_cache:
            projection = self.rng.randn(self.proj_dim, self.param_size)
            # Normalize projection vectors
            projection = projection / np.sqrt(np.sum(projection ** 2, axis=1, keepdims=True))
            self._projection_cache[key] = torch.tensor(
                projection, device=self.device, dtype=torch.float32
            )
            
        return self._projection_cache[key]

    def _compute_gradients(
        self, 
        batch_data: Any,
        parameters: Dict[str, torch.Tensor],
        train: bool = True,
        task: str = None
    ) -> torch.Tensor:
        """Compute gradients for a batch of data more efficiently."""
        
        self.objective.settn(task)
        loss_fn = self.objective.train_loss if train else self.objective.test_loss
        self.model.load_state_dict(parameters)

        if self.layer_names is None:
            params = [p for p in self.model.parameters() if p.requires_grad]
        else:
            params = [p for n, p in self.model.named_parameters()
                    if any(ln in n for ln in self.layer_names) and p.requires_grad]

        param_shapes = [p.shape for p in params]
        total_grad_dim = sum(p.numel() for p in params)
        device = self.device

        batch_size = batch_data[0].shape[0] if isinstance(batch_data, (list, tuple)) else batch_data.shape[0]
        all_grads = torch.zeros((batch_size, total_grad_dim), device=device)
        losses = torch.zeros(batch_size, device=device)

        # Loop with shared graph context
        for i in range(batch_size):
            single_input = (batch_data[0][i:i+1], batch_data[1][i:i+1])
            loss = loss_fn(self.model, parameters, single_input)

            grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=True)

            # Safe gradient fallback for unused params
            flat_grad = torch.cat([
                (torch.zeros_like(p) if g is None else g).reshape(-1)
                for g, p in zip(grads, params)
            ])

            if self.normalize_grads:
                flat_grad = flat_grad / self.norm_scaler

            all_grads[i] = torch.nan_to_num(flat_grad)
            losses[i] = loss.detach()

        return all_grads, losses.cpu()



    def cache_train_data(self, task: str = None) -> None:
        """Cache training data gradients and matrices for faster influence computation.
        
        Args:
            task: Task to cache (if None, cache all tasks)
        """
        tasks_to_cache = [task] if task else self.tns
        
        for tn in tasks_to_cache:
            print(f"Caching training data for task: {tn}")
            
            # Load checkpoint
            # self._load_checkpoint()
            parameters = self._model_make_functional()
            
            # Initialize accumulators
            train_projected_grads = []
            Q = []
            train_grads = []
            # Process training data
            grad = 0.0
            train_loader = self.train_loaders[tn]
            for batch_idx, batch in enumerate(train_loader):
                if batch_idx % 10 == 0:
                    print(f"Processing batch {batch_idx+1}/{len(train_loader)}")
                    
                # Compute gradients
                grad = self._compute_gradients(batch, parameters, True, tn)
                train_grads.append(grad)
                batch_size = batch[0].shape[0] if isinstance(batch, list) else batch.shape[0]
                grad_proj = (random_project(
                            grad,
                            batch_size,
                            device=self.device,
                            **self.projector_kwargs,
                        )(grad, ensemble_id=0) # TODO: hardcoded ensemble_id=0 for now
                        .clone()
                        .detach()
                    )
                # Compute correct prediction probability
                prob = self._compute_correct_prob(batch, parameters, tn)
                q = torch.ones_like(prob) - prob
                
                # Store results
                train_projected_grads.append(grad_proj)
                # if the batch size is 1, then we need to add a dimension to the tensor
                if batch_size == 1:
                    q = q.unsqueeze(0)
                Q.append(q)
            # Concatenate results
            
            train_projected_grads = torch.cat(train_projected_grads, dim=0)
            Q_batch = torch.cat(Q, dim=0)
            
            # Compute kernel matrix and its inverse
            kernel_matrix = train_projected_grads.T @ train_projected_grads
            #check eigen values of kernel matrix
            print("eigen values of kernel matrix", torch.linalg.eigvals(kernel_matrix))
            self.regularization = min(0, -torch.max(torch.linalg.eigvals(kernel_matrix)).item()+1e-7)
            kernel_matrix.diagonal().add_(self.regularization)
            inv_matrix = torch.linalg.inv(kernel_matrix) @ train_projected_grads.T
            
            # Store in cache
            self.inv_matrices[tn] = inv_matrix
            self.cached_Q[tn] = Q_batch
            self.is_cached[tn] = True
            
            # Clean up
            self._model_reinsert_params(parameters, register=True)
            # torch.cuda.empty_cache()
            
            print(f"Caching complete for task: {tn}")

    def influences(
        self,
        use_cache: bool = True,
        threshold: float = None,
        verbose: bool = True,
        precision: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Compute influence scores between training and test points using TRAK (Memory Optimized).

        Args:
            use_cache: Whether to use cached data (Not implemented in this version).
            threshold: Optional threshold for soft thresholding (None = no thresholding).
            verbose: Whether to print progress information.
            precision: torch.dtype to use for projections (e.g., torch.float32 or torch.float16).

        Returns:
            Influence scores matrix [num_train x num_test] (stored on CPU).
        """
        if use_cache:
             print("Warning: Caching is not yet implemented in this memory-optimized version of `influences`. Computation will proceed without cache.")

        # Prepare data loaders (using batch_size=128 as in original, adjust if needed)
        # Ensure loaders drop the last batch if it's smaller, to simplify size calculations for now
        # Alternatively, handle variable batch sizes carefully in loops. Sticking to fixed size for clarity.
        # Note: Consider setting drop_last=True if not already done in original loader setup.
        train_batch_size = 64 # Example, adjust as needed or get from loader
        test_batch_size = 64  # Example, adjust as needed or get from loader

        train_loaders = {train_tn: DataLoader(
            self.train_loaders[train_tn].dataset,
            batch_size=train_batch_size, # Use consistent batch size
            shuffle=False, # Important for deterministic order
            num_workers=self.train_loaders[train_tn].num_workers,
            drop_last=False # Crucial for simplified batch processing below
        ) for train_tn in self.tns}

        test_loaders = {test_tn: DataLoader(
            self.test_loaders[test_tn].dataset,
            batch_size=test_batch_size, # Use consistent batch size
            shuffle=False, # Important for deterministic order
            num_workers=self.test_loaders[test_tn].num_workers,
            drop_last=False # Crucial for simplified batch processing below
        ) for test_tn in self.tns}

        # Calculate sizes (adjust based on drop_last=True)
        total_train_samples = sum(len(loader.dataset)  for loader in train_loaders.values())
        total_test_samples = sum(len(loader.dataset)  for loader in test_loaders.values())

        if verbose:
            print(f"Computing influences for approx. {total_train_samples} train samples and {total_test_samples} test samples (due to drop_last=True)")
            print(f"Using {self.num_checkpoints} model checkpoints for ensemble")
            print(f"Using precision: {precision}")

        # Initialize final influence accumulator on CPU
        ensemble_influences_cpu = torch.zeros((total_test_samples, total_train_samples), dtype=torch.float32, device='cpu')

        # --- Process each checkpoint ---
        for ensemble_idx in range(self.num_checkpoints):
            if verbose:
                print(f"\n--- Processing ensemble member {ensemble_idx+1}/{self.num_checkpoints} ---")

            # Load checkpoint parameters
            try:
                parameters = self._load_checkpoint(ensemble_idx)
                if parameters is None:
                    print(f"Warning: Failed to load checkpoint for ensemble {ensemble_idx}. Skipping.")
                    continue
                # Ensure model internal state is updated if necessary (e.g., batch norm stats)
                # self.model.load_state_dict(parameters) # Already done in _compute_gradients/_compute_correct_prob
            except Exception as e:
                print(f"Error loading checkpoint {ensemble_idx}: {str(e)}. Skipping.")
                continue

            # --- Training Pass (Compute Kernel Incrementally & Cache Projs/Qs on CPU) ---
            kernel_matrix_accum = torch.zeros((self.proj_dim, self.proj_dim), dtype=precision, device=self.device)
            train_projs_cpu = [] # List to store batches of train projections on CPU
            train_Q_values_cpu = [] # List to store batches of Q values on CPU
            train_sample_count = 0

            for train_tn, train_loader in train_loaders.items():
                if verbose:
                    print(f"  Training pass for task: {train_tn}...")
                for batch_idx, batch in enumerate(train_loader):
                    current_batch_size = batch[0].shape[0] if isinstance(batch, list) else batch.shape[0]
                    sys.stdout.flush()
                    batch = tuple(d.to(self.device) for d in batch)
                    
                    grad, losses = self._compute_gradients(batch, parameters, True, train_tn) # [batch, grad_dim]
                    grad = grad.clone().detach().cpu()
                    grad_proj = random_project(
                        grad,
                        current_batch_size,
                        device="cuda",
                        **self.projector_kwargs
                    )(grad, ensemble_id=ensemble_idx).clone().to(self.device) # [batch, proj_dim]

                    # Compute correct prediction probability on GPU
                    q = (torch.ones_like(losses) - torch.exp(-losses)).to(precision) # [batch]
                    # Update kernel matrix accumulator on GPU
                    kernel_matrix_accum.addmm_(grad_proj.T, grad_proj) # proj_dim x proj_dim
                    # Move projections and Q values to CPU for storage
                    train_projs_cpu.append(grad_proj)
                    train_Q_values_cpu.append(q.cpu())
                    train_sample_count += current_batch_size
                                        # monitor memory usage
                    # Clean up GPU memory for this batch
                    # del grad, grad_proj, q
                    if verbose and (batch_idx + 1) % 10 == 0:
                        print(f"    Train batch {batch_idx+1}/{len(train_loader)} processed.")

            if verbose:
                print(f"  Training pass complete for ensemble {ensemble_idx+1}. Total train samples: {train_sample_count}")
            print("kernel_matrix_accum", kernel_matrix_accum)
            eigvals = np.linalg.eigvalsh(kernel_matrix_accum.cpu().numpy())
            print("hessian min eigval %f", np.min(eigvals).item())
            print("hessian max eigval %f", np.max(eigvals).item())
            if np.min(eigvals).item() < 0:
                self.regularization = -np.min(eigvals).item() + 1e-6
            print(f"We are using regularization {self.regularization}")
            kernel_matrix_accum.diagonal().add_(self.regularization)
            try:
                inv_kernel = torch.linalg.inv(kernel_matrix_accum.float()) # Invert in float32 for stability
                inv_kernel = inv_kernel.to(precision) # Cast back to desired precision
            except Exception as e:
                print(f"Error inverting kernel matrix: {str(e)}. Using pseudo-inverse.")
                inv_kernel = torch.linalg.pinv(kernel_matrix_accum.float()).to(precision)
            print("inv", inv_kernel)
            del kernel_matrix_accum
            # if self.device == 'cuda': torch.cuda.empty_cache()

            # --- Test Pass (Compute Influences Slice by Slice) ---
            if verbose:
                print(f"  Starting test pass for ensemble {ensemble_idx+1}...")

            member_influences_cpu = torch.zeros((total_test_samples, train_sample_count), dtype=torch.float32, device='cpu')
            test_sample_offset = 0

            for test_tn, test_loader in test_loaders.items():
                if verbose:
                    print(f"    Test pass for task: {test_tn}...")
                for batch_idx, batch in enumerate(test_loader):
                    current_batch_size = batch[0].shape[0] if isinstance(batch, list) else batch.shape[0]
                    batch = tuple(d.to(self.device) for d in batch)
                    if current_batch_size == 0: continue
                    # Compute test gradients and projections on GPU
                    grad, losses = self._compute_gradients(batch, parameters, False, test_tn) # [batch, grad_dim]
                    grad = grad.clone().detach().cpu()
                    test_grad_proj = random_project(
                        grad,
                        current_batch_size,
                        device="cuda",
                        **self.projector_kwargs
                    )(grad, ensemble_id=ensemble_idx).to(self.device) # [batch, proj_dim]
                    # Compute test_grad_proj @ inv_kernel once per test batch
                    test_proj_inv_kernel = test_grad_proj @ inv_kernel # [test_batch, proj_dim]

                    # del test_grad_proj
                    # if self.device == 'cuda': torch.cuda.empty_cache()

                    # --- Inner Loop: Iterate over cached train batches ---
                    train_sample_offset_inner = 0
                    for i in range(len(train_projs_cpu)):
                        # Move train projection batch to GPU
                        train_grad_proj_batch = train_projs_cpu[i].to(self.device, dtype=precision)
                        train_batch_size_inner = train_grad_proj_batch.shape[0]

                        # Compute influence slice: test_proj_inv_kernel @ train_proj.T
                        # (test_batch x proj_dim) @ (proj_dim x train_batch) -> (test_batch x train_batch)
                        influence_slice = test_proj_inv_kernel @ train_grad_proj_batch.T

                        # Move Q values for this train batch to GPU
                        train_q_batch = train_Q_values_cpu[i].to(self.device, dtype=precision)

                        # Apply Q factor: influence * Q (element-wise broadcast)
                        influence_slice *= train_q_batch.unsqueeze(0) # unsqueeze adds test_batch dim
                        # Store the computed slice on CPU (converting to float32 for accumulation)
                        member_influences_cpu[
                            test_sample_offset : test_sample_offset + current_batch_size,
                            train_sample_offset_inner : train_sample_offset_inner + train_batch_size_inner
                        ] = influence_slice.cpu().float()

                        train_sample_offset_inner += train_batch_size_inner              # --- End Inner Loop ---

                    test_sample_offset += current_batch_size

                    # Clean up GPU memory for this test batch
                    del test_proj_inv_kernel
                    # if self.device == 'cuda': torch.cuda.empty_cache()

                    if verbose and (batch_idx + 1) % 10 == 0:
                        print(f"      Test batch {batch_idx+1}/{len(test_loader)} processed.")

            # --- Accumulate Ensemble Influences (on CPU) ---
            ensemble_influences_cpu += member_influences_cpu

            # Clean up checkpoint-specific data
            del inv_kernel, member_influences_cpu, train_projs_cpu, train_Q_values_cpu, parameters
            # if self.device == 'cuda': torch.cuda.empty_cache()
            gc.collect() # Force garbage collection

            if verbose:
                print(f"--- Ensemble member {ensemble_idx+1} complete ---")
        # --- End Checkpoint Loop ---

        # Average ensemble influences (on CPU)
        if self.num_checkpoints > 1:
            ensemble_influences_cpu /= self.num_checkpoints

        # Apply soft thresholding if requested (on CPU)
        if threshold is not None:
            if verbose: print(f"Applying soft thresholding with threshold {threshold}...")
            # Ensure _soft_threshold operates correctly on CPU tensors or move data briefly
            ensemble_influences_cpu = self._soft_threshold(ensemble_influences_cpu, threshold)

        if verbose: print("Influence computation complete.")

        # Return transposed result (num_train x num_test) on CPU
        return ensemble_influences_cpu.T

    def inverse_hvp(self, vec):
        pass

    def _soft_threshold(self, influences: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
        """Apply soft thresholding to influence scores.
        
        This sparsifies the influence scores by setting small values to zero,
        which can help reduce noise in the attribution scores.
        
        Args:
            influences: Influence scores tensor
            threshold: Threshold value (default: 0.01)
            
        Returns:
            Sparsified influence scores
        """
        # Get the absolute values
        abs_influences = torch.abs(influences)
        
        # Create a mask for values above threshold
        mask = abs_influences > threshold
        
        # Apply soft thresholding: sign(x) * max(|x| - threshold, 0)
        sign = torch.sign(influences)
        thresholded = sign * torch.clamp(abs_influences - threshold, min=0.0)
        
        # Apply the mask
        sparsified = thresholded * mask.float()
        
        # Calculate sparsity
        sparsity = 1.0 - mask.float().mean().item()
        print(f"Applied soft thresholding with threshold {threshold}. Sparsity: {sparsity:.4f}")
        
        return sparsified