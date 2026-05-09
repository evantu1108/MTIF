"""Closed-form MTIF utilities for the ARMUL synthetic and HAR experiments."""

import torch

def inference(model, X):
    """Evaluate a linear tensor model or a callable PyTorch model on inputs."""
    if isinstance(model, torch.Tensor):
        return X @ model
    else:
        return model(X)

def loss_func_1(model, X, y, beta, lbd, d_out, N, link, device):
    """Compute the regularized task loss used by closed-form MTIF."""
    if y.shape != torch.Size([]):
        if (link == 'linear'):
            return (torch.sum(torch.square(inference(model, X) - y.squeeze()))) / len(y) +  lbd  * torch.sum(torch.square(model - beta))
        elif (link == 'logistic'):
            if (y.shape[-1] > 1): # one_hoc encoding
                print("oh yeah")
                z = inference(model, X)
                tmp = torch.exp(z)
                tmp2 = tmp @ torch.ones((d_out, 1)).to(device)
                return (torch.sum(torch.log(tmp2) - y.squeeze() * z)) / len(y)  +  lbd * 0 * torch.linalg.norm(model - beta) + lbd * 1.0 * torch.sum(torch.square(model - beta))
            else:
                z = inference(model, X)
                return (torch.sum(torch.log(1 + torch.exp(z)) - y.squeeze() * z)) / len(y)  + lbd *  torch.sum(torch.square(model-beta))
    else:
        if link == 'linear':
            return torch.square(inference(model, X) - y.squeeze())
        elif link == 'logistic':
            z = inference(model, X)
            return torch.log(1 + torch.exp(z)) - y.squeeze() * z

def compute_attribution(models, beta, x, y, num_dim, loss_func, mode, lbd, d_out, N, device, link):
    """Compute per-example MTIF scores for every source and target task pair."""
    del loss_func
    # x: list of input tensors (we use list since the number of data samples may be different for each task)
    #    size: (num_tasks, num_samples, num_dimensions)
    # y: target
    #    size: (num_tasks, num_samples)
    # num_dim: number of dimensions of the input
    # beta: regularization parameter
    # index: (task, sample)
    #         index of the data sample to compute the attribution score
    # mode: 0 for simple version, 1 for full version
    num_tasks = len(x)
    num_dim = x[0][0].shape[0]
    attribution = []
    H_ss, H_s_m_plus_one, H_m_plus_one_m_plus_one = get_hessian(models, beta, x, y, num_dim, d_out, lbd, N, device, link)
    H_st_inv, H_s_m_plus_one_inv, H_m_plus_one_m_plus_one_inv = hessian_inverse(H_ss, H_s_m_plus_one, H_m_plus_one_m_plus_one, num_tasks, num_dim, device)
    norm = torch.zeros(1).to(device)
    for i, (task_data, task_label) in enumerate(zip(x,y)):
        temp = torch.zeros([task_data.shape[0], num_tasks, num_dim]).to(device)
        for j, (target_data, target_label) in enumerate(zip(task_data, task_label)):
            loss = loss_func_1(models[i], target_data, target_label.squeeze(), beta, lbd[i], d_out, task_data.shape[0], link, device)
            loss.backward()
            norm += torch.linalg.norm(models[i].grad)
            for k in range(num_tasks):
                if (mode == 0):
                    score = H_st_inv[k][i] @ models[i].grad
                else:
                    score = H_st_inv[k][i] @ models[i].grad
                    score += H_s_m_plus_one_inv[k] @ beta.grad
                temp[j][k] = -score/2
            # reset torch gradients, very important!
            models[i].grad.data.zero_()
            # beta.grad.data.zero_()
        attribution.append(temp)
    print(norm.mean())
    return attribution

def compute_attribution_LOOut(models, beta, x, y, remove_class, LOO_data, num_dim, loss_func, mode, lbd, d_out, N, device, link):
    """Compute MTIF scores for one leave-one-out training example."""
    del loss_func
    # x: list of input tensors (we use list since the number of data samples may be different for each task)
    #    size: (num_tasks, num_samples, num_dimensions)
    # y: target
    #    size: (num_tasks, num_samples)
    # num_dim: number of dimensions of the input
    # beta: regularization parameter
    # index: (task, sample)
    #         index of the data sample to compute the attribution score
    # mode: 0 for simple version, 1 for full version
    num_tasks = len(x)
    num_dim = x[0][0].shape[0]
    H_ss, H_s_m_plus_one, H_m_plus_one_m_plus_one = get_hessian(models, beta, x, y, num_dim, d_out, lbd, N, device, link)
    H_st_inv, H_s_m_plus_one_inv, H_m_plus_one_m_plus_one_inv = hessian_inverse(H_ss, H_s_m_plus_one, H_m_plus_one_m_plus_one, num_tasks, num_dim, device)
    temp = torch.zeros([num_tasks, num_dim], dtype= torch.float32).to(device)
    loss = loss_func_1(models[remove_class], LOO_data[0], LOO_data[1], beta, lbd[remove_class], d_out, 1, link, device)
    loss.backward()
    for k in range(num_tasks):
        if (mode == 0):
            score = H_st_inv[k][remove_class] @ models[remove_class].grad
        else:
            score = H_st_inv[k][remove_class] @ models[remove_class].grad
            score += H_s_m_plus_one_inv[k] @ beta.grad
        temp[k] = -score/2
    # reset torch gradients, very important!
    models[remove_class].grad.data.zero_()
    # beta.grad.data.zero_()
    return temp

def get_hessian(models, beta, x, y, num_dim, d_out, lbd, N, device, link):
    """Return Hessian blocks for the soft-sharing multitask objective."""
    # x: list of input tensors (we use list since the number of data samples may be different for each task)
    #    size: (num_tasks, num_samples, num_dimensions)
    # y: target
    #    size: (num_tasks, num_samples)
    # num_dim: number of dimensions of the input
    # beta: regularizationtorch.autograd.grad(u, x, create_graph=True)[0] parameter
    num_tasks = len(x)
    parameters = ()
    for i in range(num_tasks):
        parameters += (models[i],)
    parameters += (beta,)

    def loss_func(*parameters):
        """Assemble the scalar objective for Hessian computation."""
        loss = torch.zeros(1).to(device)
        for i in range(num_tasks):
            loss += loss_func_1(parameters[i], x[i], y[i], parameters[-1], lbd[i], d_out, N, link, device)
        return loss

    hess = torch.autograd.functional.hessian(loss_func, parameters)
    H_ss = torch.zeros([num_tasks, num_dim, num_dim]).to(device)
    H_s_m_plus_one = torch.zeros([num_tasks, num_dim, num_dim]).to(device)
    H_m_plus_one_m_plus_one = torch.zeros([num_dim, num_dim]).to(device)
    for i in range(num_tasks):
        H_ss[i] += hess[i][i]
        H_s_m_plus_one[i] += hess[i][-1]
    H_m_plus_one_m_plus_one += hess[-1][-1]

    return H_ss, H_s_m_plus_one, H_m_plus_one_m_plus_one

def hessian_inverse(H_ss, H_s_m_plus_one, H_m_plus_one_m_plus_one, num_tasks, num_dim, device):
    """Invert the block Hessian via the Schur complement decomposition."""
    # H_ss: Hessian matrix of the loss function with respect to the model parameters
    # H_s_m_plus_one: Hessian matrix of the loss function with respect to the model parameters and beta
    # H_m_plus_one_m_plus_one: Hessian matrix of the loss function with respect to beta
    H_st_inv = torch.zeros([num_tasks, num_tasks, num_dim, num_dim]).to(device) # TODO: dimension fix, make it triangular?
    H_s_m_plus_one_inv = torch.zeros_like(H_s_m_plus_one).to(device)
    N = H_m_plus_one_m_plus_one.clone().detach().to(device)
    cached_inverse = []
    for i in range(num_tasks):
        inv = torch.inverse(H_ss[i])
        N -= H_s_m_plus_one[i].t() @ inv @ H_s_m_plus_one[i]
        cached_inverse.append(inv)
    H_m_plus_one_m_plus_one_inv = torch.inverse(N)
    cached_mat = dict()
    for i in range(num_tasks):
        cached_mat[i] = cached_inverse[i] @ H_s_m_plus_one[i]
        H_s_m_plus_one_inv[i] = - cached_mat[i] @ H_m_plus_one_m_plus_one_inv
        H_st_inv[i][i] += cached_inverse[i]
        for j in range(i+1):
            H_st_inv[i][j] -= H_s_m_plus_one_inv[i] @ cached_mat[j].t()
            H_st_inv[j][i] = H_st_inv[i][j].clone().t()
    return H_st_inv, H_s_m_plus_one_inv, H_m_plus_one_m_plus_one_inv

# def loss_func(model, output, beta, y):
#     # temporary placeholder for calculating the loss (including regularization)
#     return nn.CrossEntropyLoss()(output, y) + beta*torch.norm(output - beta, p=2)
