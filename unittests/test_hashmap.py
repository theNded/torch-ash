import pytest
import torch
from ash import HashMap


class TestMap:
    capacity = 100000
    device = torch.device("cuda:0")

    def _generate_keys(self, dim, num):
        keys = (
            torch.arange(num, dtype=torch.int32, device=self.device)
            .view(-1, 1)
            .tile((1, dim))
        )
        perm = torch.randperm(len(keys), device=self.device)
        keys = keys[perm]
        return keys

    def _init_block(self, dim, value_dims):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

    def _insert_find_single_value_block(self, dim, value_dim, num):
        hashmap = HashMap(dim, value_dim, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = torch.rand(num, value_dim, device=self.device)

        hashmap.insert(keys, values)

        masks, indices, found_values = hashmap.find(
            keys, return_indices=True, return_values=True
        )
        assert masks.sum() == num

        assert torch.allclose(found_values, hashmap.values["default"][indices])

    def _insert_find_value_list_block(self, dim, value_dims, num):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = [
            torch.rand(num, value_dim, device=self.device) for value_dim in value_dims
        ]

        hashmap.insert(keys, values)

        masks, indices, found_values = hashmap.find(
            keys, return_indices=True, return_values=True
        )
        assert masks.sum() == num

        for i, value_dim in enumerate(value_dims):
            assert torch.allclose(
                found_values[i], hashmap.values[f"default_{i}"][indices]
            )

    def _insert_find_value_dict_block(self, dim, value_dims, num):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = {
            key: torch.rand(num, value_dim, device=self.device)
            for key, value_dim in value_dims.items()
        }

        hashmap.insert(keys, values)

        masks, indices, found_values = hashmap.find(
            keys, return_indices=True, return_values=True
        )
        assert masks.sum() == num

        for key, value_dim in value_dims.items():
            assert torch.allclose(found_values[key], hashmap.values[key][indices])

    def _items_single_value_block(self, dim, value_dim, num):
        hashmap = HashMap(dim, value_dim, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = torch.rand(num, value_dim, device=self.device)

        hashmap.insert(keys, values)

        active_keys, active_indices, active_values = hashmap.items(
            return_indices=True, return_values=True
        )
        assert len(active_keys) == num
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)
        sorted_keys, _ = torch.sort(keys, dim=0)
        assert torch.all(sorted_active_keys == sorted_keys)

        assert torch.allclose(active_values, hashmap.values["default"][active_indices])

    def _items_value_list_block(self, dim, value_dims, num):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = [
            torch.rand(num, value_dim, device=self.device) for value_dim in value_dims
        ]

        hashmap.insert(keys, values)

        active_keys, active_indices, active_values = hashmap.items(
            return_indices=True, return_values=True
        )
        assert len(active_keys) == num
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)
        sorted_keys, _ = torch.sort(keys, dim=0)
        assert torch.all(sorted_active_keys == sorted_keys)

        for i, value_dim in enumerate(value_dims):
            assert torch.allclose(
                active_values[i], hashmap.values[f"default_{i}"][active_indices]
            )

    def _items_value_dict_block(self, dim, value_dims, num):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = {
            key: torch.rand(num, value_dim, device=self.device)
            for key, value_dim in value_dims.items()
        }

        hashmap.insert(keys, values)

        active_keys, active_indices, active_values = hashmap.items(
            return_indices=True, return_values=True
        )
        assert len(active_keys) == num
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)
        sorted_keys, _ = torch.sort(keys, dim=0)
        assert torch.all(sorted_active_keys == sorted_keys)

        for key, value_dim in value_dims.items():
            assert torch.allclose(
                active_values[key], hashmap.values[key][active_indices]
            )

    def _resize_value_dict_block(self, dim, value_dims, num):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = {
            key: torch.rand(num, value_dim, device=self.device)
            for key, value_dim in value_dims.items()
        }

        hashmap.insert(keys, values)
        hashmap.resize(self.capacity * 2)

        active_keys, active_indices, active_values = hashmap.items(
            return_indices=True, return_values=True
        )
        assert len(active_keys) == num
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)
        sorted_keys, _ = torch.sort(keys, dim=0)
        assert torch.all(sorted_active_keys == sorted_keys)

        for key, value_dim in value_dims.items():
            assert torch.allclose(
                active_values[key], hashmap.values[key][active_indices]
            )

    def _state_dict_block(self, dim, value_dims, num, path):
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)

        keys = self._generate_keys(dim, num)

        values = {
            key: torch.rand(num, value_dim, device=self.device)
            for key, value_dim in value_dims.items()
        }

        hashmap.insert(keys, values)
        state_dict = hashmap.state_dict()
        torch.save(state_dict, path)
        del hashmap
        del state_dict

        state_dict = torch.load(path, map_location=self.device)
        hashmap = HashMap(dim, value_dims, self.capacity, self.device)
        hashmap.load_state_dict(state_dict, strict=False)

        active_keys, active_indices, active_values = hashmap.items(
            return_indices=True, return_values=True
        )
        assert len(active_keys) == num
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)
        sorted_keys, _ = torch.sort(keys, dim=0)
        assert torch.all(sorted_active_keys == sorted_keys)

        for key, value_dim in value_dims.items():
            assert torch.allclose(
                active_values[key], hashmap.values[key][active_indices]
            )

    def test_init(self):
        self._init_block(1, 1)
        self._init_block(2, [1, 2, 3])
        self._init_block(3, {"a": 4, "b": 10, "c": 1})

    def test_insert(self):
        self._insert_find_single_value_block(1, 1, self.capacity)
        self._insert_find_value_list_block(2, [1, 2, 3], self.capacity)
        self._insert_find_value_dict_block(3, {"a": 4, "b": 10, "c": 1}, self.capacity)

    def test_item(self):
        self._items_single_value_block(1, 1, self.capacity)
        self._items_value_list_block(2, [1, 2, 3], self.capacity)
        self._items_value_dict_block(3, {"a": 4, "b": 10, "c": 1}, self.capacity)

    def test_resize(self):
        self._resize_value_dict_block(3, {"a": 4, "b": 10, "c": 1}, self.capacity)

    def test_state_dict(self, tmp_path):
        self._state_dict_block(
            3, {"a": 4, "b": 10, "c": 1}, self.capacity, tmp_path / "state_dict.pt"
        )

    def test_multivalue_insert_after_other_allocations(self):
        """Regression: the per-value blob sizes used to live in a temporary
        device vector that was freed before the kernel read them. Force
        allocator churn between the context construction and the kernel and
        check every value of every key."""
        value_dims = {"a": 4, "b": 10, "c": 1, "d": 3}
        for _ in range(10):
            hashmap = HashMap(3, value_dims, 5000, self.device)
            keys = self._generate_keys(3, 5000)
            values = {
                k: torch.rand(5000, d, device=self.device) for k, d in value_dims.items()
            }
            # Allocator noise
            _ = [torch.empty(1 << 16, device=self.device) for _ in range(8)]
            hashmap.insert(keys, values)

            masks, indices, found = hashmap.find(
                keys, return_indices=True, return_values=True
            )
            assert masks.all()
            for k in value_dims:
                assert torch.equal(found[k], values[k])

    def test_erase_reinsert_recycles_heap(self):
        capacity = 1000
        hashmap = HashMap(3, 2, capacity, self.device)

        keys = self._generate_keys(3, capacity)
        values = torch.rand(capacity, 2, device=self.device)
        hashmap.insert(keys, values)
        assert hashmap.size() == capacity

        # Erase half and fill the freed slots with new keys.
        erased_keys, kept_keys = keys[: capacity // 2], keys[capacity // 2 :]
        hashmap.erase(erased_keys)
        assert hashmap.size() == capacity - capacity // 2
        masks, _ = hashmap.find(erased_keys, return_indices=True)[:2]
        assert not masks.any()

        new_keys = erased_keys + capacity
        new_values = torch.rand(len(new_keys), 2, device=self.device)
        hashmap.insert(new_keys, new_values)
        assert hashmap.size() == capacity

        # Recycled slots are unique and in range
        _, indices = hashmap.items(return_indices=True)
        assert len(torch.unique(indices)) == capacity
        assert indices.min() >= 0 and indices.max() < capacity

        masks, _, found = hashmap.find(
            new_keys, return_indices=True, return_values=True
        )
        assert masks.all() and torch.equal(found, new_values)
        masks, _, found = hashmap.find(
            kept_keys, return_indices=True, return_values=True
        )
        assert masks.all() and torch.equal(found, values[capacity // 2 :])

    def test_insert_beyond_capacity_is_safe(self):
        capacity = 100
        hashmap = HashMap(3, 1, capacity, self.device)
        keys = self._generate_keys(3, capacity * 2)
        with pytest.warns(UserWarning, match="dropped"):
            hashmap.insert(keys, torch.rand(len(keys), 1, device=self.device))
        assert hashmap.size() <= capacity

        # The map stays consistent: unique, in-range indices
        _, indices = hashmap.items(return_indices=True)
        assert len(torch.unique(indices)) == hashmap.size()
        assert indices.max() < capacity
