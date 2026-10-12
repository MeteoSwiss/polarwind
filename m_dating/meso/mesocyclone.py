from datetime import datetime
from typing import cast
import numpy
import pandas

from m_dating.config.meso import MesoObjectSettings, MesoDetectionSettings
from m_dating.data.shear_group import ShearGroupPool
from m_dating.data.mesocyclone import MesoObject, MesoGeometry, ShearGroupRepresentative
from m_dating.meso.utils import threshold_for_ranges


def extract_meso_objects(shear_group_pool: ShearGroupPool, detection_settings: MesoDetectionSettings,
                         meso_object_settings: MesoObjectSettings) -> list[MesoObject]:
    """Group shear groups by timestamp, cell and rotation type, confirm each candidate
    rotation against the detection settings, and build the resulting `MesoObject` list.

    :param shear_group_pool: Pool of shear groups to extract meso objects from.
    :param detection_settings: Settings used to confirm rotation candidates.
    :param meso_object_settings: Settings used to build each meso object.
    :return: The list of extracted meso objects.
    """

    _pool_df = shear_group_pool.df

    meso_object_list = []
    for (timestamp, cell_id,
         rotation_type), meso_candidate_df in _pool_df.groupby(["timestamp", "cell_id", "rotation_type"]):

        if not _rotation_is_confirmed(meso_candidate_df, detection_settings):
            continue

        meso_object_shear_group_pool = ShearGroupPool(meso_candidate_df)
        meso_object_list.append(_build_meso_object(meso_object_shear_group_pool, meso_object_settings))

    return meso_object_list


def _rotation_is_confirmed(meso_candidate_df: pandas.DataFrame, detection_settings: MesoDetectionSettings) -> bool:
    """Check a rotation candidate against the second radar and vertical depth criteria."""

    if len(meso_candidate_df) == 0:
        return False

    # Second radar criterion
    if (detection_settings.second_radar_criterion.near
            and (meso_candidate_df.range.median() <= detection_settings.second_radar_criterion.range_near)
            and len(meso_candidate_df.radar_name.unique()) == 1):
        return False

    # Vertical depth criterion
    vertical_depth = meso_candidate_df.z.max() - meso_candidate_df.z.min()
    if not vertical_depth >= threshold_for_ranges(meso_candidate_df.range.min(),
                                                  detection_settings.vertical_size_threshold):
        return False

    return True


def _build_meso_object(meso_object_shear_group_pool: ShearGroupPool,
                       meso_object_settings: MesoObjectSettings) -> MesoObject:
    """Aggregate a pool of shear groups belonging to the same meso object into a `MesoObject`."""

    _df = meso_object_shear_group_pool.df

    assert _df["timestamp"].nunique() == 1, "Multiple timestamps in meso object"
    assert _df["cell_id"].nunique() == 1, "Multiple cell IDs in meso object "
    assert _df["rotation_type"].nunique() == 1, "Multiple rotation types in meso object"

    timestamp = _df.timestamp.iloc[0]
    cell_id = _df.cell_id.iloc[0]
    rotation_type = _df.rotation_type.iloc[0]

    x = numpy.average(_df.x, weights=_df.area)
    y = numpy.average(_df.y, weights=_df.area)
    zmin = _df.z.min()
    zmax = _df.z.max()
    vertical_depth = zmax - zmin
    range_min = _df.range.min()
    range_max = _df.range.max()



    percentiles = meso_object_settings.shear_group_percentiles
    repr_at_percentile = {
        percentile: _select_representative_at_percentile(meso_object_shear_group_pool, percentile)
        for percentile in percentiles
    }

    representatives = {
        int(percentile): ShearGroupRepresentative(shear_group_id=repr_row.shear_group_id,
                                                   rotational_velocity=repr_row.rotational_velocity,
                                                   vorticity=repr_row.vorticity,
                                                   area=repr_row.area,
                                                   rank=repr_row['rank'])

        for percentile, repr_row in repr_at_percentile.items()
    }

    area_percentile = dict(zip(percentiles, numpy.percentile(_df.area, percentiles)))
    area_mean = _df.area.mean()

    rotation_diameter_percentile = dict(zip(percentiles, numpy.percentile(_df.rotation_diameter, percentiles)))
    rotation_diameter_mean = _df.rotation_diameter.mean()

    rotational_velocity_percentile = dict(zip(percentiles, numpy.percentile(_df.rotational_velocity, percentiles)))
    rotational_velocity_mean = _df.rotational_velocity.mean()

    vorticity_percentile = dict(zip(percentiles, numpy.percentile(_df.vorticity, percentiles)))
    vorticity_mean = _df.vorticity.mean()

    rank_percentile = dict(zip(percentiles, numpy.percentile(_df['rank'], percentiles)))
    rank_mean = _df['rank'].mean()

    radars = list(_df.radar_name.unique())
    n_radars = len(radars)

    meso_object_shear_groups = meso_object_shear_group_pool.to_shear_group_essentials()
    n_groups = len(meso_object_shear_groups)

    meso_geometry = MesoGeometry(x=x,
                                 y=y,
                                 zmin=zmin,
                                 zmax=zmax,
                                 vertical_depth=vertical_depth,
                                 area_mean=area_mean,
                                 area_percentile=area_percentile,
                                 rotation_diameter_mean=rotation_diameter_mean,
                                 rotation_diameter_percentile=rotation_diameter_percentile)

    return MesoObject(timestamp=timestamp,
                      cell_id=cell_id,
                      rotation_type=rotation_type,
                      rotational_velocity_percentile=rotational_velocity_percentile,
                      rotational_velocity_mean=rotational_velocity_mean,
                      vorticity_percentile=vorticity_percentile,
                      vorticity_mean=vorticity_mean,
                      rank_mean=rank_mean,
                      rank_percentile=rank_percentile,
                      geometry=meso_geometry,
                      representatives=representatives,
                      radars=radars,
                      n_radars=n_radars,
                      n_groups=n_groups,
                      range_min=range_min,
                      range_max=range_max,
                      shear_groups=meso_object_shear_groups)


def _select_representative_at_percentile(meso_object_shear_group_pool: ShearGroupPool, percentile: float) -> pandas.Series:
    """Select a representative using a multi-dimensional distance function with equal weights, and
     minimizing the distance from the corresponding percentiles.
    """

    _df = meso_object_shear_group_pool.df.copy(deep=True)

    _df.reset_index(drop=True, inplace=True)

    # Normalize data
    rotv = _normalize(numpy.asarray(_df.rotational_velocity))
    vort = _normalize(numpy.asarray(_df.vorticity))
    area = _normalize(numpy.asarray(_df.area))

    # rows: shear_group members, columns: parameters
    z = numpy.array([rotv, vort, area]).transpose()

    percentile_mediod = numpy.percentile(z, percentile, axis=0)
    z_shifted = z - percentile_mediod

    # Give equal wieght to all parameters
    distances = numpy.diag(z_shifted @ z_shifted.transpose())

    return _df.iloc[numpy.argmin(distances)]


def _normalize(x: numpy.ndarray) -> numpy.ndarray:
    """Return `x` standardized to zero mean and unit standard deviation."""
    norm = numpy.std(x) if numpy.std(x) > 0 else 1
    return (x - numpy.mean(x)) / norm
