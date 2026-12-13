import torch
from ash import ASHEngine
import pytest


class TestEngine:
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

    def _insert_find_block(self, dim, num):
        engine = ASHEngine(dim=dim, capacity=self.capacity, device=self.device)

        keys = self._generate_keys(dim=dim, num=num)

        engine.insert_keys(keys)
        assert engine.size() == num

        indices, masks = engine.find(keys)
        assert masks.sum() == num

        unique_indices = torch.unique(indices, sorted=True)
        assert len(unique_indices) == num
        assert unique_indices.eq(
            torch.arange(num, dtype=torch.int32, device=self.device)
        ).all()

    def _insert_erase_block(self, dim, num):
        engine = ASHEngine(dim=dim, capacity=self.capacity, device=self.device)

        keys = self._generate_keys(dim=dim, num=num)

        engine.insert_keys(keys)
        assert engine.size() == num

        engine.erase(keys)
        assert engine.size() == 0

    def _insert_duplicate_block(self, dim, num):
        engine = ASHEngine(dim=dim, capacity=self.capacity, device=self.device)

        # duplicate 3 times. can be inserted once but found twice
        keys = self._generate_keys(dim=dim, num=num)
        dup_keys = keys.tile((3, 1))
        perm = torch.randperm(len(dup_keys), device=self.device)
        dup_keys = dup_keys[perm]

        engine.insert_keys(dup_keys)
        assert engine.size() == num

        # could be found all the times
        indices, masks = engine.find(dup_keys)
        assert masks.sum() == num * 3

        unique_indices = torch.unique(indices, sorted=True)
        assert len(unique_indices) == num
        assert unique_indices.eq(
            torch.arange(num, dtype=torch.int32, device=self.device)
        ).all()

    def _items_block(self, dim, num):
        engine = ASHEngine(dim=dim, capacity=self.capacity, device=self.device)

        keys = self._generate_keys(dim=dim, num=num)

        engine.insert_keys(keys)
        assert engine.size() == num

        active_keys, active_indices = engine.items()
        sorted_inserted_keys, _ = torch.sort(keys, dim=0)
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)

        assert sorted_active_keys.eq(sorted_inserted_keys).all()

    def _state_dict_block(self, dim, num, path):
        engine = ASHEngine(dim=dim, capacity=self.capacity, device=self.device)

        keys = self._generate_keys(dim=dim, num=num)
        engine.insert_keys(keys)

        state_dict = engine.state_dict()
        torch.save(state_dict, path)
        del engine

        state_dict = torch.load(path, map_location=self.device)

        engine = ASHEngine(dim=dim, capacity=self.capacity, device=self.device)
        engine.load_state_dict(state_dict)

        active_keys, active_indices = engine.items()
        assert len(active_keys) == num
        sorted_inserted_keys, _ = torch.sort(keys, dim=0)
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)

        assert sorted_active_keys.eq(sorted_inserted_keys).all()

    def _resize_block(self, dim, key_nums, old_capacity, new_capacity):
        engine = ASHEngine(dim=dim, capacity=old_capacity, device=self.device)
        keys = self._generate_keys(dim=dim, num=key_nums)

        engine.insert_keys(keys)
        assert engine.size() == key_nums

        engine.resize(new_capacity)
        active_keys, active_indices = engine.items()
        assert len(active_keys) == key_nums
        sorted_inserted_keys, _ = torch.sort(keys, dim=0)
        sorted_active_keys, _ = torch.sort(active_keys, dim=0)

    def _multivalue_block(self, dim, num, old_capacity, new_capacity):
        engine = ASHEngine(dim=dim, capacity=old_capacity, device=self.device)
        old_embeddings = {
            "0": torch.zeros(old_capacity, dtype=torch.int64, device=self.device)
            .view(-1, 1)
            .tile((1, dim)),
            "1": torch.zeros(old_capacity, dtype=torch.float32, device=self.device)
            .view(-1, 1)
            .tile((1, dim)),
        }

        keys = self._generate_keys(dim=dim, num=num)
        values = {
            "0": keys.clone().long() * 2,
            "1": keys.clone().float() * 4,
        }

        # Insert/find multi-keys
        engine.insert(keys, values, old_embeddings)
        indices, masks = engine.find(keys)
        assert masks.sum() == num
        assert torch.eq(old_embeddings["0"][indices], keys.long() * 2).all()
        assert torch.allclose(old_embeddings["1"][indices], keys.float() * 4)

        # Resize multi-keys
        new_embeddings = {
            "0": torch.zeros(new_capacity, dtype=torch.int64, device=self.device)
            .view(-1, 1)
            .tile((1, dim)),
            "1": torch.zeros(new_capacity, dtype=torch.float32, device=self.device)
            .view(-1, 1)
            .tile((1, dim)),
        }
        engine.resize(new_capacity, old_embeddings, new_embeddings)

        indices, masks = engine.find(keys)
        assert masks.sum() == num
        assert torch.eq(new_embeddings["0"][indices], keys.long() * 2).all()
        assert torch.allclose(new_embeddings["1"][indices], keys.float() * 4)

    # Basics
    def test_insert_find(self):
        self._insert_find_block(dim=1, num=self.capacity)
        self._insert_find_block(dim=2, num=self.capacity)
        self._insert_find_block(dim=3, num=self.capacity)
        self._insert_find_block(dim=4, num=self.capacity)

    def test_insert_erase(self):
        self._insert_erase_block(dim=1, num=self.capacity)
        self._insert_erase_block(dim=2, num=self.capacity)
        self._insert_erase_block(dim=3, num=self.capacity)
        self._insert_erase_block(dim=4, num=self.capacity)

    @pytest.mark.filterwarnings("ignore:insertions")
    def test_insert_duplicate(self):
        self._insert_duplicate_block(dim=1, num=self.capacity)
        self._insert_duplicate_block(dim=2, num=self.capacity)
        self._insert_duplicate_block(dim=3, num=self.capacity)
        self._insert_duplicate_block(dim=4, num=self.capacity)

    # States
    def test_items_1d(self):
        self._items_block(dim=1, num=self.capacity)
        self._items_block(dim=2, num=self.capacity)
        self._items_block(dim=3, num=self.capacity)
        self._items_block(dim=4, num=self.capacity)

    @pytest.mark.filterwarnings("ignore:empty")
    def test_state_dict(self, tmp_path):
        self._state_dict_block(dim=1, num=0, path=tmp_path / "state_dict.pt")
        self._state_dict_block(dim=2, num=0, path=tmp_path / "state_dict.pt")
        self._state_dict_block(dim=3, num=0, path=tmp_path / "state_dict.pt")
        self._state_dict_block(dim=4, num=0, path=tmp_path / "state_dict.pt")

        self._state_dict_block(dim=1, num=self.capacity, path=tmp_path / "state_dict.pt")
        self._state_dict_block(dim=2, num=self.capacity, path=tmp_path / "state_dict.pt")
        self._state_dict_block(dim=3, num=self.capacity, path=tmp_path / "state_dict.pt")
        self._state_dict_block(dim=4, num=self.capacity, path=tmp_path / "state_dict.pt")

    def test_resize(self):
        self._resize_block(
            dim=1,
            key_nums=self.capacity // 2,
            old_capacity=self.capacity,
            new_capacity=self.capacity // 2,
        )
        self._resize_block(
            dim=1,
            key_nums=self.capacity,
            old_capacity=self.capacity,
            new_capacity=self.capacity * 2,
        )
        self._resize_block(
            dim=3,
            key_nums=self.capacity // 2,
            old_capacity=self.capacity,
            new_capacity=self.capacity // 2,
        )
        self._resize_block(
            dim=3,
            key_nums=self.capacity,
            old_capacity=self.capacity,
            new_capacity=self.capacity * 2,
        )

    def test_multivalue(self):
        self._multivalue_block(
            dim=1,
            num=self.capacity // 2,
            old_capacity=self.capacity,
            new_capacity=self.capacity // 2,
        )
        self._multivalue_block(
            dim=1,
            num=self.capacity,
            old_capacity=self.capacity,
            new_capacity=self.capacity * 2,
        )
        self._multivalue_block(
            dim=3,
            num=self.capacity // 2,
            old_capacity=self.capacity,
            new_capacity=self.capacity // 2,
        )
        self._multivalue_block(
            dim=3,
            num=self.capacity,
            old_capacity=self.capacity,
            new_capacity=self.capacity * 2,
        )

    @pytest.mark.filterwarnings("ignore:Positional args")
    def test_state_dict_legacy_positional_args(self):
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        engine.insert_keys(self._generate_keys(dim=3, num=10))
        state_dict = engine.state_dict(None, "engine.", False)
        assert state_dict["engine._size"].item() == 10
        assert all(k.startswith("engine.") for k in state_dict)

    def test_state_dict_is_up_to_date(self):
        """The size/keys/indices buffers must be filled before collecting."""
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        keys = self._generate_keys(dim=3, num=10)
        engine.insert_keys(keys)
        state_dict = engine.state_dict()
        assert state_dict["_size"].item() == 10
        assert torch.equal(
            torch.sort(state_dict["_keys"][:10], dim=0)[0], torch.sort(keys, dim=0)[0]
        )

    def test_load_state_dict_into_non_empty_engine(self):
        src = ASHEngine(dim=3, capacity=1000, device=self.device)
        src_keys = self._generate_keys(dim=3, num=300)
        src.insert_keys(src_keys)
        state_dict = src.state_dict()
        src_indices, _ = src.find(src_keys)

        # A destination full of unrelated entries
        dst = ASHEngine(dim=3, capacity=1000, device=self.device)
        stale_keys = self._generate_keys(dim=3, num=500) + 10000
        dst.insert_keys(stale_keys)
        assert dst.size() == 500

        dst.load_state_dict(state_dict)
        assert dst.size() == 300
        _, stale_masks = dst.find(stale_keys)
        assert not stale_masks.any()
        indices, masks = dst.find(src_keys)
        assert masks.all()
        assert torch.equal(indices, src_indices)

        # The heap state is consistent: new keys do not collide with old slots
        new_keys = self._generate_keys(dim=3, num=700) + 20000
        dst.insert_keys(new_keys)
        assert dst.size() == 1000
        _, all_indices = dst.items()
        assert len(torch.unique(all_indices)) == 1000

    def test_erase_reinsert_recycles_slots(self):
        capacity = 1000
        engine = ASHEngine(dim=3, capacity=capacity, device=self.device)
        keys = self._generate_keys(dim=3, num=capacity)
        engine.insert_keys(keys)

        engine.erase(keys[:400])
        assert engine.size() == 600
        _, masks = engine.find(keys[:400])
        assert not masks.any()

        engine.insert_keys(keys[:400] + capacity)
        assert engine.size() == capacity
        _, indices = engine.items()
        assert len(torch.unique(indices)) == capacity
        assert indices.max() < capacity

        # Erasing duplicates and missing keys is harmless
        engine.erase(torch.cat([keys[600:700], keys[600:700], keys[:10] + 5 * capacity]))
        assert engine.size() == capacity - 100

    def test_erase_accepts_non_int32_keys(self):
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        keys = self._generate_keys(dim=3, num=50)
        engine.insert_keys(keys)
        with pytest.warns(UserWarning, match="not int32"):
            engine.erase(keys.long())
        assert engine.size() == 0

    @pytest.mark.filterwarnings("ignore:empty")
    def test_empty_inputs(self):
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        empty = torch.empty((0, 3), dtype=torch.int32, device=self.device)
        engine.insert_keys(empty)
        engine.erase(empty)
        indices, masks = engine.find(empty)
        assert len(indices) == 0 and len(masks) == 0
        assert engine.size() == 0

    def test_capacity_fully_filled(self):
        # Used to lose keys: the underlying table ran out of excess slots.
        for dim in (1, 3):
            engine = ASHEngine(dim=dim, capacity=50000, device=self.device)
            keys = self._generate_keys(dim=dim, num=50000)
            engine.insert_keys(keys)
            assert engine.size() == 50000
            _, masks = engine.find(keys)
            assert masks.all()

    def test_grid_like_keys_do_not_cluster(self):
        # Regular 3D integer grids, including negative coordinates
        n = 40
        r = torch.arange(-n // 2, n // 2, dtype=torch.int32, device=self.device)
        keys = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).view(-1, 3)
        engine = ASHEngine(dim=3, capacity=len(keys), device=self.device)
        engine.insert_keys(keys)
        assert engine.size() == len(keys)
        _, masks = engine.find(keys)
        assert masks.all()

    def test_to_same_device_keeps_state(self):
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        keys = self._generate_keys(dim=3, num=50)
        engine.insert_keys(keys)
        assert engine.to(self.device) is engine
        assert engine.cuda() is engine
        assert engine.size() == 50
        _, masks = engine.find(keys)
        assert masks.all()

    def test_to_cpu_not_implemented(self):
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        with pytest.raises(NotImplementedError):
            engine.to("cpu")

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
    def test_to_other_device_preserves_state(self):
        engine = ASHEngine(dim=3, capacity=100, device=self.device)
        keys = self._generate_keys(dim=3, num=50)
        engine.insert_keys(keys)
        other = engine.to("cuda:1")
        assert other.size() == 50
        _, masks = other.find(keys.to("cuda:1"))
        assert masks.all()
