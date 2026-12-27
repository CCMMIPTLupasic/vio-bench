from pathlib import Path
p=Path('tools/native_joint/revision_model.py')
s=p.read_text()
assert 'first_visible_index' not in s
s=s.replace('class RevisionModel:', '''def first_visible_index(point, target, prediction, weights, latest):
    """Choose coordinates within surviving buffer rows. Latest controls visibility."""
    if not latest.numel():
        return latest
    _, groups = torch.unique(torch.stack((point, target), dim=1), dim=0,
                             sorted=True, return_inverse=True)
    visible = (weights > 0).all(dim=1)
    first_time = torch.full_like(latest, torch.iinfo(torch.int64).max)
    first_time.scatter_reduce_(0, groups[visible], prediction[visible], reduce="amin")
    eligible = visible & (prediction == first_time[groups])
    first = torch.full_like(latest, len(point))
    first.scatter_reduce_(0, groups[eligible], torch.nonzero(eligible).flatten(), reduce="amin")
    return torch.where(visible[latest], first[groups[latest]], latest)


class RevisionModel:''')
s=s.replace('        self.nu = float(c.get', '''        self.coordinate_policy = c.get("coordinate_policy", "latest")
        if self.coordinate_policy not in ("latest", "first_visible"):
            raise ValueError("Invalid coordinate_policy")
        self.nu = float(c.get''')
s=s.replace('            model="latest unique tracker revisions + correlated pixel/depth Student-t",','''            model=self.coordinate_policy + " unique tracker revisions + correlated pixel/depth Student-t",
            coordinate_policy=self.coordinate_policy,''')
s=s.replace('        self.targets = targets[:, idx]', '''        coordinate_idx = idx
        if self.coordinate_policy == "first_visible":
            coordinate_idx = first_visible_index(
                kk, jj, self.buffer.prediction, self.buffer.raw_weights, idx
            )
        self.targets = targets[:, coordinate_idx]''')
p.write_text(s)
