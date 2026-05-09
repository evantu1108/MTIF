import abc
from typing import Any, List, Optional, Dict, Iterator, Tuple
from functools import lru_cache
import concurrent.futures

import numpy as np
import torch
from torch import nn
from torch.utils import data


def _set_attr(obj, names, val):
    if len(names) == 1:
        setattr(obj, names[0], val)
    else:
        _set_attr(getattr(obj, names[0]), names[1:], val)


def _del_attr(obj, names):
    if len(names) == 1:
        delattr(obj, names[0])
    else:
        _del_attr(getattr(obj, names[0]), names[1:])


class BaseObjective(abc.ABC):
    """An abstract adapter that provides torch-influence with project-specific information
    about how training and test objectives are computed.

    In order to use torch-influence in your project, a subclass of this module should be
    created that implements this module's four abstract methods.
    """

    @abc.abstractmethod
    def train_outputs(self, model: nn.Module, batch: Any) -> torch.Tensor:
        """Returns a batch of model outputs (e.g., logits, probabilities) from a batch of data.

        Args:
            model: the model.
            batch: a batch of training data.

        Returns:
            the model outputs produced from the batch.
        """

        raise NotImplementedError()

    @abc.abstractmethod
    def train_loss_on_outputs(self, outputs: torch.Tensor, batch: Any) -> torch.Tensor:
        """Returns the **mean**-reduced loss of the model outputs produced from a batch of data.

        Args:
            outputs: a batch of model outputs.
            batch: a batch of training data.

        Returns:
            the loss of the outputs over the batch.

        Note:
            There may be some ambiguity in how to define :meth:`train_outputs()` and
            :meth:`train_loss_on_outputs()`: what point in the forward pass deliniates
            outputs from loss function? For example, in binary classification, the
            outputs can reasonably be taken to be the model logits or normalized probabilities.

            For standard use of influence functions, both choices produce the same behaviour.
            However, if using the Gauss-Newton Hessian approximation for influence functions,
            we require that :meth:`train_loss_on_outputs()` be convex in the model
            outputs.

        See also:
            :class:`CGInfluenceModule`
            :class:`LiSSAInfluenceModule`
        """

        raise NotImplementedError()

    @abc.abstractmethod
    def train_regularization(self, params: torch.Tensor) -> torch.Tensor:
        """Returns the regularization loss at a set of model parameters.

        Args:
            params: a flattened vector of model parameters.

        Returns:
            the regularization loss.
        """

        raise NotImplementedError()

    def train_loss(self, model: nn.Module, params: torch.Tensor, batch: Any, reduction='mean') -> torch.Tensor:
        """Returns the **mean**-reduced regularized loss of a model over a batch of data.

        This method should not be overridden for most use cases. By default, torch-influence
        takes and expects the overall training loss to be::

            outputs = train_outputs(model, batch)
            loss = train_loss_on_outputs(outputs, batch) + train_regularization(params)

        Args:
            model: the model.
            params: a flattened vector of the model's parameters.
            batch: a batch of training data.

        Returns:
            the training loss over the batch.
        """

        return self.train_loss_on_outputs(self.train_outputs(model, batch), batch, reduction) 

    @abc.abstractmethod
    def test_loss(self, model: nn.Module, params: torch.Tensor, batch: Any) -> torch.Tensor:
        """Returns the **mean**-reduced loss of a model over a batch of data.

        Args:
            model: the model.
            params: a flattened vector of the model's parameters.
            batch: a batch of test data.

        Returns:
            the test loss over the batch.
        """

        raise NotImplementedError()


class DataLoaderMixin:
    def _loader_wrapper(self): ...
    def _joint_loader_wrapper(self): ...
    def _random_loader_wrapper(self): ...


class ModelParamsMixin:
    def _model_params(self): ...
    def _model_make_functional(self): ...
    

class BaseInfluenceModule(DataLoaderMixin, ModelParamsMixin, abc.ABC):
    """The core module that contains convenience methods for computing influence functions.

    Args:
        model: the model of interest.
        objective: an implementation of :class:`BaseObjective`.
        train_loader: a training dataset loader.
        test_loader: a test dataset loader.
        device: the device on which operations are performed.
    """

    def __init__(
            self,
            model: nn.Module,
            objective: BaseObjective,
            train_loader: Dict[str, data.DataLoader],
            test_loader: Dict[str, data.DataLoader],
            device: torch.device
    ):
        model.eval()
        self.model = model.to(device)
        self.device = device

        self.is_model_functional = False
        self.params_names = tuple(name for name, _ in self._model_params())
        self.params_shape = tuple(p.shape for _, p in self._model_params())
        self.hessian = None
        self.objective = objective
        self.train_loaders = train_loader
        self.test_loaders = test_loader

        

    @abc.abstractmethod
    def inverse_hvp(self, vec: torch.Tensor) -> torch.Tensor:
        """Computes an inverse-Hessian vector product, where the Hessian is specifically
        that of the (mean) empirical risk over the training dataset.

        Args:
            vec: a vector.

        Returns:
            the inverse-Hessian vector product.
        """

        raise NotImplementedError()

    # ====================================================
    # Interface functions
    # ====================================================

    def train_loss_grad(self, train_idxs: List[int]) -> torch.Tensor:
        """Returns the gradient of the (mean) training loss over a set of training
        data points with respect to the model's flattened parameters.

        Args:
            train_idxs: the indices of the training points.

        Returns:
            the loss gradient at the training points.
        """

        return self._loss_grad(train_idxs, train=True)

    def test_loss_grad(self, test_idxs: List[int], test_tn: str) -> torch.Tensor:
        """Returns the gradient of the (mean) test loss over a set of test
        data points with respect to the model's flattened parameters.

        Args:
           test_idxs: the indices of the test points.

        Returns:
           the loss gradient at the test points.
        """

        return self._loss_grad(test_idxs, tn=test_tn, train=False)

    def stest(self, test_idxs: List[int], test_tn:str) -> torch.Tensor:
        """This function simply composes :func:`inverse_hvp` with :func:`test_loss_grad`.

        In the original influence function paper, the resulting vector was called
        :math:`\mathbf{s}_{\mathrm{test}}`.

        Args:
            test_idxs: the indices of the test points.

        Returns:
            the :math:`\mathbf{s}_{\mathrm{test}}` vector.
        """
        return self.inverse_hvp(self.test_loss_grad(test_idxs, test_tn))

    def influences(
            self,
            train_idxs: List[int],
            train_tn:str,
            test_idxs: List[int],
            test_tn: str,
            stest: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Returns the influence scores of a set of training data points with respect to
        the (mean) test loss over a set of test data points.

        Specifically, this method returns a 1D tensor of ``len(train_idxs)`` influence scores.
        These scores estimate the following quantities:

            Let :math:`\mathcal{L}_0` be the (mean) test loss of the current model
            over the input test points. Suppose we produce a new model by (1) removing
            the ``train_idxs[i]``-th example from the training dataset and (2) retraining
            the model on this one-smaller dataset. Let :math:`\mathcal{L}` be the (mean)
            test loss of the **new** model over the input test points. Then the ``i``-th
            influence score estimates :math:`\mathcal{L} - \mathcal{L}_0`.

        Args:
            train_idxs: the indices of the training points.
            test_idxs: the indices of the test points.
            stest: this method requires the :math:`\mathbf{s}_{\mathrm{test}}` vector of
                the input test points. If not ``None``, this argument will be used taken as
                :math:`\mathbf{s}_{\mathrm{test}}`. Otherwise, :math:`\mathbf{s}_{\mathrm{test}}`
                will be computed internally with :meth:`stest`.

        Returns:
            the influence scores.
        """
        stest = self.stest(test_idxs, test_tn) if (stest is None) else stest.to(self.device)
        scores = []
        train_grads = []
        for grad_z, _ in self._loss_grad_loader_wrapper(batch_size=1, subset=train_idxs, tn=train_tn, train=True):
            s1 = grad_z @ stest
            train_grads.append(grad_z)
            scores.append(s1)
        torch.save(train_grads, f"AUTOGRAD_train_grads.pt")
        return torch.stack(scores) / len(self.train_loaders[train_tn].dataset)

    # ====================================================
    # Private helper functions
    # ====================================================

    # Model and parameter helpers

    def _model_params(self, with_names=True):
        assert not self.is_model_functional
        return tuple((name, p) if with_names else p for name, p in self.model.named_parameters() if p.requires_grad)

    def _model_make_functional(self):
        assert not self.is_model_functional
        params = tuple(p.detach().requires_grad_() for p in self._model_params(False))

        for name in self.params_names:
            _del_attr(self.model, name.split("."))
        self.is_model_functional = True

        return params

    def _model_reinsert_params(self, params, register=False):
        for name, p in zip(self.params_names, params):
            _set_attr(self.model, name.split("."), torch.nn.Parameter(p) if register else p)
        self.is_model_functional = not register

    def _flatten_params_like(self, params_like):
        vec = []
        cnt = 0
        for p, param in zip(params_like, self.params_shape):
            if p is None:
                zero_tensor = torch.zeros(param, device=self.device)
                vec.append(zero_tensor.view(-1))
            else:
                vec.append(p.view(-1))
        return torch.cat(vec)

    def _reshape_like_params(self, vec):
        pointer = 0
        split_tensors = []
        for dim in self.params_shape:
            num_param = dim.numel()
            split_tensors.append(vec[pointer: pointer + num_param].view(dim))
            pointer += num_param
        return tuple(split_tensors)

    # Data helpers

    def _transfer_to_device(self, batch):
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        elif isinstance(batch, (tuple, list)):
            return type(batch)(self._transfer_to_device(x) for x in batch)
        elif isinstance(batch, dict):
            return {k: self._transfer_to_device(x) for k, x in batch.items()}
        else:
            raise NotImplementedError()

    def _loader_wrapper(self, train, tn, batch_size=None, subset=None, sample_n_batches=-1):
        loader = self.train_loaders[tn] if train else self.test_loaders[tn]
        batch_size = loader.batch_size if (batch_size is None) else batch_size

        if subset is None:
            dataset = loader.dataset
        else:
            subset = np.array(subset)
            if len(subset.shape) != 1 or len(np.unique(subset)) != len(subset):
                raise ValueError()
            if np.any((subset < 0) | (subset >= len(loader.dataset))):
                raise IndexError()
            dataset = data.Subset(loader.dataset, indices=subset)

        if sample_n_batches > 0:
            num_samples = sample_n_batches
            sampler = data.RandomSampler(data_source=dataset, replacement=False, num_samples=num_samples)
    
        else:
            sampler = None

        new_loader = data.DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=sampler,
            collate_fn=loader.collate_fn,
            num_workers=loader.num_workers,
            worker_init_fn=loader.worker_init_fn,
        )

        data_left = len(dataset)
        for batch in new_loader:
            batch = self._transfer_to_device(batch)
            size = min(batch_size, data_left)  # deduce batch size
            yield batch, size
            data_left -= size

    def _joint_loader_wrapper(
        self,
        train: bool = True,
        batch_size: Optional[int] = None,
        subset: Optional[List[int]] = None,
        sample_n_batches: int = -1
    ) -> Iterator[Tuple[Dict[str, Any], int]]:
        """
        Wrapper for joint loading of batches from multiple tasks.
        
        Args:
            train: Whether to use training or test loaders
            batch_size: Optional batch size override
            subset: Optional subset of indices to use
            sample_n_batches: Number of batches to sample (-1 for all)
            
        Yields:
            Tuple of (batch dict mapping task names to batches, effective batch size)
        """
        loaders = self.train_loaders
        base_loader = loaders[self.tns[0]]
        batch_size = batch_size or base_loader.batch_size

        samplers = {}
        if sample_n_batches > 0:
            num_samples = sample_n_batches * batch_size
            for tn in self.tns:
                dataset = loaders[tn].dataset
                samplers[tn] = data.RandomSampler(dataset, replacement=False, num_samples=num_samples)

        new_loaders = {
            tn: data.DataLoader(
                dataset=loaders[tn].dataset,
                batch_size=batch_size,
                shuffle=False,
                sampler=samplers.get(tn),
                collate_fn=loaders[tn].collate_fn,
                num_workers=loaders[tn].num_workers,
                worker_init_fn=getattr(loaders[tn], 'worker_init_fn', None),
            )
            for tn in self.tns
        }

        # Use zip to iterate synchronously over loaders (assumes all datasets are of equal size or aligned)
        for batch_group in zip(*(new_loaders[tn] for tn in self.tns)):
            batches = {tn: self._transfer_to_device(batch) for tn, batch in zip(self.tns, batch_group)}
            yield batches, batch_size

    def _random_loader_wrapper(self, train, batch_size=None, subset=None, sample_n_batches=-1):
        loaders = self.train_loaders
        batch_size = loaders[self.tns[0]].batch_size if (batch_size is None) else batch_size


        data_left = len(loaders[self.tns[0]].dataset)
        for _ in range(sample_n_batches):
            if sample_n_batches > 0:
                samplers = dict()
                batch_size = batch_size
                num_samples = len(loaders) * batch_size
                for tn in self.tns:
                    rand_task_num = np.random.randint(0, max(1,num_samples-len(self.tns)))+1
                    samplers[tn] = data.RandomSampler(data_source=loaders[tn].dataset, replacement=False, num_samples=rand_task_num)
                    num_samples -= rand_task_num
            else:
                sampler = None

            new_loaders = []
            for tn in self.tns:
                new_loaders.append(data.DataLoader(
                    dataset=loaders[tn].dataset,
                    batch_size=samplers[tn].num_samples,
                    shuffle=False,
                    sampler=samplers[tn] if sample_n_batches > 0 else None,
                    collate_fn=loaders[tn].collate_fn,
                    num_workers=loaders[tn].num_workers,
                    worker_init_fn=loaders[tn].worker_init_fn,
                ))
            for batches in zip(*[loader for loader in new_loaders]):
                batches = {tn: self._transfer_to_device(batch) for tn, batch in zip(self.tns, batches)}
                size = min(batch_size, data_left)
                yield batches, size
                data_left -= size


    # Loss and autograd helpers

    def _loss_grad_loader_wrapper(self, train, tn, **kwargs):
        params = self._model_params(with_names=False)
        flat_params = self._flatten_params_like(params)
        self.objective.settn(tn)
        for batch, batch_size in self._loader_wrapper(train=train, tn=tn, **kwargs):
            # print("batch:", batch[0][1])
            loss_fn = self.objective.train_loss if train else self.objective.test_loss
            loss = loss_fn(model=self.model, params=flat_params, batch=batch)
            yield self._flatten_params_like(torch.autograd.grad(loss, params, allow_unused=True)), batch_size

    def _loss_grad(self, idxs, train, tn):
        grad = 0.0
        test_grads = []
        for grad_batch, batch_size in self._loss_grad_loader_wrapper(subset=idxs, train=train, tn=tn):
            grad = grad + grad_batch * batch_size
            test_grads.append(grad_batch)
        torch.save(test_grads, f"AUTOGRAD_test_grads.pt")
        return grad / len(idxs)

    def _hvp_at_batch(self,batches, flat_params, vec, gnh, explicit=True):

        def f(theta_):
            self._model_reinsert_params(self._reshape_like_params(theta_))
            loss = 0.0
            for tn in self.tns:
                self.objective.settn(tn)
                loss += self.objective.train_loss(self.model, theta_, batches[tn]) 
                # print(f"loss: {loss}, number of samples: {sum(batches[tn][1])}")
            return loss / len(self.tns)

        def out_f(theta_):
            self._model_reinsert_params(self._reshape_like_params(theta_))
            return sum(self.objective.train_outputs(self.model, batch) for batch in batches)

        def loss_f(out_):
            return sum(self.objective.train_loss_on_outputs(out_, batch) for batch in batches)

        def reg_f(theta_):
            return self.objective.train_regularization(theta_)

        if gnh:
            y, jvp = torch.autograd.functional.jvp(out_f, flat_params, v=vec)
            hjvp = torch.autograd.functional.hvp(loss_f, y, v=jvp)[1]
            gnhvp_batch = torch.autograd.functional.vjp(out_f, flat_params, v=hjvp)[1]
            return gnhvp_batch + torch.autograd.functional.hvp(reg_f, flat_params, v=vec)[1]
        elif explicit:
            if self.hessian is None:
                self.hessian = torch.autograd.functional.hessian(f, flat_params)
                torch.save(self.hessian, 'hessian.pt')
            return self.hessian @ vec
        else:
            return torch.autograd.functional.hvp(f, flat_params, v=vec)[1]

    def validate_task_names(self, task_names: List[str]) -> None:
        """Validate that all provided task names exist in loaders."""
        for tn in task_names:
            if tn not in self.train_loaders or tn not in self.test_loaders:
                raise ValueError(f"Task {tn} not found in both train and test loaders")

    def _compute_task_hessian(self, tn: str, flat_params: torch.Tensor) -> torch.Tensor:
        hess = 0.0
        for batch, batch_size in self._loader_wrapper(tn=tn, train=True):
            hess_batch = self._compute_batch_hessian(batch, flat_params)
            hess = hess + hess_batch * batch_size
            del hess_batch
            torch.cuda.empty_cache()
        return hess

    @lru_cache(maxsize=32)
    def _compute_batch_hessian(self, batch_key: str, params_key: str) -> torch.Tensor:
        # Implementation
        pass

    def compute_multi_task_hessian(self, use_parallel: bool = False) -> torch.Tensor:
        if use_parallel:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                futures = {executor.submit(self._compute_task_hessian, tn): tn 
                          for tn in self.tns}
                return sum(future.result() for future in futures)
        else:
            return sum(self._compute_task_hessian(tn) for tn in self.tns)


class LiSSAInfluenceModule(BaseInfluenceModule):
    def __init__(self, *args, enable_monitoring: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.enable_monitoring = enable_monitoring
        self.convergence_history = []
        
    def _log_convergence(self, iteration: int, error: float) -> None:
        if self.enable_monitoring:
            self.convergence_history.append((iteration, error))

