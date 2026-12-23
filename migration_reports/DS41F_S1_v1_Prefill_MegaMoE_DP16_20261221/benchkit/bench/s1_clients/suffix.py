def distinguish_case(ids, prefix_length, request_index, rate, role):
    """Keep the first page after the target prefix distinct across cached S1 cases."""
    case = 2 * (2, 4, 6).index(rate) + int(role == "p-only")
    # The historical random vocabulary is 1000..4999. A case-specific token at
    # exactly the first uncached position prevents hits on an earlier case's suffix.
    ids[prefix_length] = 8192 + 512 * case + (request_index % 512)
    return ids
