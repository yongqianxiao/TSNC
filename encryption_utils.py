#!/usr/bin/env python
# -*- coding: UTF-8 -*-
'''
@Project : srcDeepEDMD
@File    : encryption_utils_backup.py
@IDE     : PyCharm
@Author  : Yongqian Xiao (xiaoyongqian18@nudt.edu.cn)
@Date    : 2025/4/24 16:51
@Function: Modify encryption() function to unify time
'''

import torch
import os, random, time
import numpy as np
from BuildCharDict import CharacterEmbeddingDictionary
import hashlib

MAX_ENCRYPTION_TIME = 247  # Maximum encryption time for max block_num and feature_dim


# New function: Generate random seed sequence using cryptographically secure methods
def generate_secure_seeds(main_seed, password, length=100):
    """
    Generate a sequence of random seeds using cryptographically secure methods, combined with password information.

    Args:
        main_seed: Main seed used to initialize CSPRNG.
        password: Password string used to increase randomness.
        length: Length of the generated seed sequence.

    Returns:
        seeds_list: Sequence of random seeds.
    """
    # Initialize random state using combination of main seed and password
    combined_input = f"{main_seed}:{password}"
    random_data = hashlib.sha512(combined_input.encode()).digest()

    # Create seed sequence
    seeds_list = []
    for i in range(length):
        # Generate a new random data block each time, using the previous random data block, index, and password substring
        # Use password substrings of different lengths to increase variation
        password_chunk = password[i % len(password):] + password[:i % len(password)]
        new_input = random_data + str(i).encode() + password_chunk.encode()
        random_data = hashlib.sha512(new_input).digest()

        # Convert random data block to a 32-bit integer
        new_seed = int.from_bytes(random_data[:4], byteorder='big') % (2 ** 32 - 1)
        seeds_list.append(new_seed)

    return seeds_list


def set_seed_for_encryption(seed):
    """
    Set seed specifically for encryption function, without affecting Python's random module.
    This ensures determinism of encryption while not interfering with external random number generation.

    Args:
        seed: Seed value.
    """
    # Only set seeds for numpy and torch, do not set for Python's random module
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Note: random.seed() and PYTHONHASHSEED are not set here


def set_seed(seed):
    """
    Set seeds for all random number generators to ensure reproducibility.
    Args:
        seed: Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def layer_norm(x, epsilon=1e-5, alpha=1.0, beta=0.0):
    """
    Perform layer normalization on input tensor.

    Args:
        x: Input tensor, shape (n, 1) or any shape.
        epsilon: Small constant for numerical stability.
        alpha: Scaling parameter (optional).
        beta: Shift parameter (optional).

    Returns:
        Normalized tensor, same shape as input.
    """
    # Calculate mean and variance
    mean = np.mean(x)
    var = np.var(x)

    # Normalize
    x_norm = (x - mean) / np.sqrt(var + epsilon)

    # Optional scaling and shifting (similar to learnable parameters)
    return alpha * x_norm + beta


def string_to_number_hash(text):
    if not text:
        return 0
    # Use SHA256 hash to ensure every character affects the result
    hash_object = hashlib.sha256(text.encode('utf-8'))
    # Take the first 4 bytes of the hash and convert to integer
    hash_bytes = hash_object.digest()[:4]
    return int.from_bytes(hash_bytes, byteorder='big')


def timestamp_seed(is_millisecond=True):
    """
    Generate seed based on current timestamp.

    :param is_millisecond: Whether to use millisecond precision.
    :return: Integer seed.
    """
    if is_millisecond:
        seed = int(round(time.time() * 1000))
    else:
        seed = int(round(time.time()))
    seed = seed % (2 ** 32 - 1)
    return seed


def get_string_feature(passwd: str, seed_seq, count, feature_dim: int = 128, act_type: int = 3):
    """
    Get feature vector from string.

    :param passwd: Password string.
    :param seed_seq: Random seed sequence.
    :param count: Seed sequence counter, recording which seed is currently used.
    :param feature_dim: Feature dimension.
    :param act_type: 0, 1: linear evolution, 2: tanh; 3: layer_norm
    :return: (features, new_count) Feature vector and updated counter.
    """
    # Initialize character embedding dictionary using current seed
    char_dict = CharacterEmbeddingDictionary(feature_dim, seed_seq[count - 1])
    count -= 1

    feature_mat = char_dict.get_embeddings(passwd)
    feature_mat = sigmoid(feature_mat)
    str_len, feat_dim = feature_mat.shape

    # Generate matrices A and B using different seeds
    np.random.seed(seed_seq[count - 1])
    count -= 1
    A = np.random.rand(feat_dim, feat_dim)

    np.random.seed(seed_seq[count - 2])
    count -= 1
    B = np.random.rand(feat_dim, feat_dim)

    scaling_factor = 0.1  # This value can be adjusted
    A = A * scaling_factor / np.sqrt(feat_dim)
    B = B * scaling_factor / np.sqrt(feat_dim)

    # Initialize feature vector
    np.random.seed(seed_seq[count - 3])
    count -= 1
    z_k = np.random.rand(feat_dim, 1)

    # Iterate based on sequence features
    if act_type == 0:
        for i in range(str_len):
            z_k = A @ z_k + B @ feature_mat[i:i + 1, :].T
        seq_feat = z_k
    elif act_type == 2:
        for i in range(str_len):
            z_k = np.tanh(A @ z_k + B @ feature_mat[i:i + 1, :].T)
        seq_feat = z_k
    elif act_type == 3:
        for i in range(str_len):
            embed_feat = feature_mat[i:i + 1, :].T
            BU = B @ embed_feat
            z_k = layer_norm(A @ z_k + BU)
        seq_feat = z_k

    return seq_feat, count


def stochastic_block(x, seed, input_dim, output_dim):
    """
    Forward process of stochastic neural network block implemented using NumPy.

    Args:
        x: Input data, NumPy array of shape [batch_size, input_dim].
        seed: Random seed used to initialize weights.
        input_dim: Input feature dimension.
        output_dim: Output feature dimension.

    Returns:
        tuple: (features, probability)
            - features: Output features, shape [batch_size, output_dim].
            - probability: Probability value from sigmoid output, shape [batch_size, 1].
    """
    # Save current random state
    rng_state = np.random.get_state()

    # Set random seed to ensure reproducibility
    np.random.seed(seed)

    # Number of hidden layer neurons is twice the input features
    hidden_dim = input_dim * 2

    # Use Xavier initialization for weights
    # For ReLU activation function, He initialization would be better
    scale_fc1 = np.sqrt(2.0 / input_dim)
    scale_fc2 = np.sqrt(2.0 / hidden_dim)
    scale_feat = np.sqrt(2.0 / hidden_dim)
    scale_prob = np.sqrt(2.0 / hidden_dim)

    # Initialize weights and biases
    W1 = np.random.randn(input_dim, hidden_dim) * scale_fc1
    b1 = np.random.randn(hidden_dim, 1)

    W2 = np.random.randn(hidden_dim, hidden_dim) * scale_fc2
    b2 = np.random.randn(hidden_dim, 1)

    W_feat = np.random.randn(hidden_dim, output_dim) * scale_feat
    b_feat = np.random.randn(output_dim, 1)

    W_prob = np.random.randn(hidden_dim, 1) * scale_prob
    b_prob = np.random.randn(1, 1)

    # Restore random state
    np.random.set_state(rng_state)

    # Forward propagation
    # First hidden layer
    h1 = np.tanh(np.dot(W1.T, x) + b1)
    # Second hidden layer
    h2 = np.tanh(np.dot(W2.T, h1) + b2)
    # Feature output
    features = np.dot(W_feat.T, h2) + b_feat

    # Probability output (via sigmoid function)
    probability = sigmoid(np.dot(W_prob.T, h2) + b_prob)
    new_seed = int(probability[0, 0] * (2 ** 32 - 1))
    return features, new_seed


def encryption(seed, passwd, feat_dim=128, block_num=3, use_fixed_dim=True, use_fixed_block_num=True,
               info_collector=None, print_time=True, is_same_time=False):
    """
    Encryption function - Uses seed sequence generated based on CSPRNG, combined with password information to enhance security.
    Optionally make all calculations consume the same amount of time to prevent timing side-channel attacks.

    Args:
        seed: Main seed.
        passwd: Password string.
        feat_dim: Feature dimension.
        block_num: Number of blocks.
        use_fixed_dim: Whether to use fixed dimension.
        use_fixed_block_num: Whether to use fixed number of blocks.
        info_collector: Information collector function.
        print_time: Whether to print elapsed time information.
        is_same_time: Whether to make all calculations consume the same amount of time.

    Returns:
        passwd_feat: Password feature vector.
    """
    # Define maximum allowed number of blocks and feature dimension
    MAX_BLOCK_NUM = 10
    MAX_FEAT_DIM = 400

    # Save original requested parameter values
    requested_block_num = block_num
    requested_feat_dim = feat_dim

    # Set initial seed - Use specialized function, does not affect Python's random module
    set_seed_for_encryption(seed)
    start_time = time.time()

    # First calculate the hash of the password to enhance seed randomness
    password_hash = string_to_number_hash(passwd)

    # Generate new seed using combination of password hash and main seed
    combined_seed = (seed ^ password_hash) % (2 ** 32 - 1)

    if info_collector:
        info_collector(f"Original seed: {seed}, Password hash: {password_hash}, Combined seed: {combined_seed}")

    # Generate cryptographically secure random seed sequence, also using password to increase randomness
    seed_seq = generate_secure_seeds(combined_seed, passwd, 100)
    count = 100  # Seed sequence counter

    if info_collector:
        info_collector(f"Generated {count} cryptographically secure random seeds")

    # Check password length, if greater than 64, perform SHA-256 hashing
    if len(passwd) > 64 or True:
        hash_object = hashlib.sha256(passwd.encode('utf-8'))
        # Get hexadecimal representation
        passwd = hash_object.hexdigest()  # This will be a string of length 64
        if print_time:  # Only print password hash when time printing is needed
            print(passwd)

    # Get string features, using secure seed sequence
    # Calculate using maximum feature dimension to maintain consistent calculation time
    passwd_feat, count = get_string_feature(passwd=passwd, seed_seq=seed_seq, count=count,
                                            feature_dim=MAX_FEAT_DIM, act_type=3)

    # Record initial feature vector information
    if info_collector:
        info_collector(f"Initial feature vector dimension: {passwd_feat.shape[0]}")
        info_collector(f"Remaining random seeds count: {count}")

    # If not using fixed block number, dynamically generate block number (but actual calculation always uses max block number)
    actual_block_num = requested_block_num
    if not use_fixed_block_num:
        # Generate random vector using secure seed
        np.random.seed(seed_seq[count - 1])
        count -= 1

        random_vector = np.random.rand(1, passwd_feat.shape[0])
        block_num_factor = sigmoid(np.dot(random_vector, passwd_feat))[0, 0]

        # Set minimum block number
        block_num_min = 3

        # Denormalize and round up
        actual_block_num = int(np.ceil(block_num_factor * (MAX_BLOCK_NUM - block_num_min) + block_num_min))

        # Report generated block number
        if info_collector:
            info_collector(f"Dynamically generated block number: {actual_block_num}")

    # Create a random state using the same seed to ensure the same dimension index is selected for the same input
    dimension_seed = seed_seq[count - 1]
    count -= 1
    np.random.seed(dimension_seed)

    # Store processing results of each block
    block_results = []

    # Decide the number of blocks to process
    blocks_to_process = MAX_BLOCK_NUM if is_same_time else actual_block_num

    current_dim = passwd_feat.shape[0]
    # Process all blocks
    for i in range(blocks_to_process):
        input_dim = current_dim

        # Decide output dimension of current block
        if i == actual_block_num - 1 and i < blocks_to_process:
            # Last block uses requested feature dimension
            actual_output_dim = requested_feat_dim
        elif not use_fixed_dim and i < actual_block_num - 1:
            # Middle blocks, if not using fixed dimension, generate dynamically
            # Generate random vector using secure seed
            np.random.seed(seed_seq[count - 1])
            # count -= 1

            random_vector = np.random.rand(1, current_dim)
            dim_factor = sigmoid(np.dot(random_vector, passwd_feat))[0, 0]

            # Set minimum feature dimension
            feat_dim_min = 128

            # Denormalize and round up
            actual_output_dim = int(np.ceil(dim_factor * (MAX_FEAT_DIM - feat_dim_min) + feat_dim_min))

            # Report generated feature dimension
            if info_collector and i < actual_block_num:
                info_collector(f"Dynamically generated feature dimension for block {i + 1}: {actual_output_dim}")
        else:
            # Middle blocks, use fixed dimension
            actual_output_dim = requested_feat_dim

        # Record processing information for each block
        if info_collector and i < actual_block_num:
            info_collector(f"Processing block {i + 1}/{actual_block_num}: Input dim {input_dim} -> Output dim {actual_output_dim}")

        # Use next seed in secure seed sequence
        block_seed = seed_seq[count - 1]
        count -= 1

        # Execute stochastic block processing
        full_output, new_prob_seed = stochastic_block(passwd_feat, seed=block_seed,
                                                      input_dim=input_dim, output_dim=actual_output_dim)

        # If additional computation is needed to make total time consistent
        if is_same_time:
            # Calculate actual computation of current neural network layer
            # Main computational cost comes from matrix multiplication operations
            # Hidden layer dimension is twice the input dimension
            hidden_dim = input_dim * 2

            # Calculate actual computation of current configuration
            # W1.T @ x: (hidden_dim, input_dim) @ (input_dim, 1) = hidden_dim * input_dim
            # W2.T @ h1: (hidden_dim, hidden_dim) @ (hidden_dim, 1) = hidden_dim * hidden_dim
            # W_feat.T @ h2: (output_dim, hidden_dim) @ (hidden_dim, 1) = output_dim * hidden_dim
            # W_prob.T @ h2: (1, hidden_dim) @ (hidden_dim, 1) = hidden_dim
            current_ops = (hidden_dim * input_dim) + (hidden_dim * hidden_dim) + (actual_output_dim * hidden_dim) + hidden_dim

            # Calculate maximum possible computation
            max_hidden_dim = MAX_FEAT_DIM * 2
            max_ops = (max_hidden_dim * MAX_FEAT_DIM) + (max_hidden_dim * max_hidden_dim) + (MAX_FEAT_DIM * max_hidden_dim) + max_hidden_dim

            # Calculate missing operations to be added
            missing_ops = max_ops - current_ops

            if missing_ops > 0:
                # Use additional matrix multiplication operations to supplement computation
                np.random.seed((block_seed + 3) % (2 ** 32 - 1))  # Use different seed to avoid interference

                # Calculate dimension of padding matrix so its multiplication operations are close to missing_ops
                padding_dim = int(np.sqrt(missing_ops))

                if info_collector and i < actual_block_num:
                    info_collector(f"Padding computation: Missing {missing_ops} operations, using {padding_dim}x{padding_dim} matrix")

                # Create random matrix and vector
                pad_matrix = np.random.randn(padding_dim, padding_dim)
                pad_vector = np.random.randn(padding_dim, 1)

                # Execute padding computation and ensure it's not optimized away by compiler
                pad_result = np.dot(pad_matrix, pad_vector)
                # Perform some operations on result to ensure it's not optimized away
                _ = np.sum(np.abs(pad_result))

        # If this is a block we need to keep (less than actual_block_num)
        if i < actual_block_num:
            # Add to result list
            block_results.append(full_output)

            # Update password feature vector (for next block processing)
            passwd_feat = full_output

            # Update current dimension
            current_dim = actual_output_dim
        else:
            # For unwanted blocks, we still need to perform calculation but not save results
            # If in is_same_time mode, we need to prepare appropriate input vector for next iteration
            if is_same_time and i + 1 < blocks_to_process:
                # Create a random vector as input for the next block
                np.random.seed((block_seed + 5) % (2 ** 32 - 1))
                passwd_feat = np.random.randn(MAX_FEAT_DIM, 1)  # Use maximum dimension to ensure maximum computation
                current_dim = MAX_FEAT_DIM

        # Generate another secure seed based on newly generated probability seed
        # Combine partial password information to enhance randomness
        passwd_chunk = passwd[i % len(passwd):i % len(passwd) + 8]
        combined_seed_info = f"{new_prob_seed}:{passwd_chunk}"
        new_secure_seed = int(hashlib.sha256(combined_seed_info.encode()).digest()[0:4].hex(), 16) % (2 ** 32 - 1)

        # Add newly generated secure seed to end of sequence for use if needed
        if count < 10:  # If seeds are less than 10, replenish
            seed_seq.append(new_secure_seed)
            count += 1
            if info_collector:
                info_collector(f"Adding new secure seed, currently remaining: {count}")

    # Get final result (output of the last block)
    passwd_feat = block_results[-1] if block_results else passwd_feat

    # Record final feature vector information
    if info_collector:
        info_collector(f"Final feature vector dimension: {passwd_feat.shape[0]}")
        info_collector(f"Remaining unused secure seeds count: {count}")

    end_time = time.time()
    if print_time:
        print("Elapsed time: {:.2f} ms".format((end_time - start_time) * 1000))
    return passwd_feat
