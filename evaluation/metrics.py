def hit_at_k(expected_ids, retrieved_ids, k=3):

    retrieved = retrieved_ids[:k]

    return int(bool(set(expected_ids) & set(retrieved)))


def reciprocal_rank_at_k(expected_ids, retrieved_ids, k=3):

    expected = set(expected_ids)

    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):

        if chunk_id in expected:
            return 1 / rank

    return 0.0


def precision_at_k(expected_ids, retrieved_ids, k=3):

    relevant = set(expected_ids) & set(retrieved_ids[:k])

    return len(relevant) / k


def recall_at_k(expected_ids, retrieved_ids, k=3):

    expected = set(expected_ids)

    if not expected:
        return 0.0

    relevant = expected & set(retrieved_ids[:k])

    return len(relevant) / len(expected)


if __name__ == "__main__":

    expected_ids = [4, 5]

    retrieved_ids = [8, 4, 3]

    print("Hit@3:", hit_at_k(expected_ids, retrieved_ids))

    print("RR@3:", reciprocal_rank_at_k(expected_ids, retrieved_ids))

    print("Precision@3:", precision_at_k(expected_ids, retrieved_ids))

    print("Recall@3:", recall_at_k(expected_ids, retrieved_ids))
