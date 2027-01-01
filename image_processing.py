# -*- coding: utf-8 -*-
"""
image_processing.py — Modelo (lógica de imagen y DICOM).

Contiene toda la lógica de procesamiento médico, independiente de la interfaz:

  * Detección y carga de series CT con SimpleITK (mantiene la geometría física:
    spacing, origen y dirección).
  * Interpretación del objeto de registro espacial DICOM con pydicom
    (extracción de la matriz rígida 4x4 y resolución de su sentido de aplicación).
  * Remuestreo rígido de la imagen secundaria sobre la rejilla de la primaria.
  * Generación de los modos de fusión (grises, mezcla, falso color, tablero, barrido).

Este módulo no importa Qt y puede probarse de forma independiente.
"""

import os

import numpy as np
import pydicom
import SimpleITK as sitk

# ---------------------------------------------------------------------------
# UIDs DICOM de interés
# ---------------------------------------------------------------------------
SOP_CLASS_CT = "1.2.840.10008.5.1.4.1.1.2"
SOP_CLASS_SPATIAL_REGISTRATION = "1.2.840.10008.5.1.4.1.1.66.2"
SOP_CLASS_RT_STRUCT = "1.2.840.10008.5.1.4.1.1.481.3"
SOP_CLASS_RT_PLAN = "1.2.840.10008.5.1.4.1.1.481.5"
SOP_CLASS_RT_DOSE = "1.2.840.10008.5.1.4.1.1.481.2"

# ---------------------------------------------------------------------------
# Orientaciones de corte disponibles en el visor
# ---------------------------------------------------------------------------
ORIENTATIONS = ("axial", "coronal", "sagittal")

# ---------------------------------------------------------------------------
# Modos de fusión (valor, etiqueta visible)
# ---------------------------------------------------------------------------
MODE_PRIMARY = "primaria"
MODE_SECONDARY = "secundaria"
MODE_ORIGINAL = "original"
MODE_BLEND = "mezcla"
MODE_FALSE_COLOR = "falso_color"
MODE_CHECKERBOARD = "tablero"
MODE_DIVIDER = "barrido"

FUSION_MODES = [
    (MODE_PRIMARY, "Primaria (fija)"),
    (MODE_SECONDARY, "Secundaria registrada"),
    (MODE_ORIGINAL, "Secundaria original (sin registrar)"),
    (MODE_BLEND, "Mezcla en grises (Alpha)"),
    (MODE_FALSE_COLOR, "Falso color (verde/rosa)"),
    (MODE_CHECKERBOARD, "Tablero de ajedrez"),
    (MODE_DIVIDER, "Barrido con divisor"),
]

# ---------------------------------------------------------------------------
# Presets de ventana de escala de grises (nivel, ancho) en HU.
# El valor None representa "Auto": percentiles de los volúmenes cargados.
# ---------------------------------------------------------------------------
WINDOW_PRESETS = [
    ("Auto (percentiles)", None),
    ("Pulmón", (-600, 1500)),
    ("Abdomen", (40, 400)),
    ("Hueso", (400, 1500)),
    ("Tejidos blandos", (40, 350)),
    ("Cerebro", (40, 80)),
    ("Mediastino", (40, 350)),
]


def window_from_level_width(level, width):
    """Convierte (nivel, ancho) de una ventana HU a (vmin, vmax)."""
    level = float(level)
    width = float(width)
    return level - width / 2.0, level + width / 2.0


class SeriesInfo:
    """Metadatos de una serie CT detectada en una carpeta."""

    __slots__ = ("series_uid", "description", "num_slices", "frame_of_reference")

    def __init__(self, series_uid, description, num_slices, frame_of_reference):
        self.series_uid = series_uid
        self.description = description
        self.num_slices = num_slices
        self.frame_of_reference = frame_of_reference

    def label(self):
        """Etiqueta legible para los desplegables de la interfaz."""
        tail = self.frame_of_reference[-8:] if self.frame_of_reference else "?"
        return f"{self.description}  ({self.num_slices} cortes, FOR {tail})"


class CTVolume:
    """Volumen CT 3D junto con su geometría física (spacing/origen).

    Almacena la imagen SimpleITK (referencia geométrica canónica) y una copia
    en numpy con forma (z, y, x) para el renderizado de cortes.
    `coverage` es una imagen SimpleITK uint8 (opcional) que vale 1 donde el
    volumen tiene datos reales y 0 donde es relleno del remuestreo; se usa
    para que la fusión muestre la primaria en las zonas sin datos.
    """

    def __init__(self, image, info, coverage=None):
        self._image = image
        self.info = info
        self._coverage = coverage
        self._coverage_array = (
            sitk.GetArrayFromImage(coverage) if coverage is not None else None
        )
        self._array = sitk.GetArrayFromImage(image).astype(np.float32)
        spacing_xyz = np.asarray(image.GetSpacing(), dtype=float)
        # Orden (z, y, x) para que coincida con las dimensiones del array.
        self._spacing_mm = spacing_xyz[::-1]
        self._phys_mm = np.asarray(self._array.shape, dtype=float) * self._spacing_mm

    @property
    def image(self):
        """Imagen SimpleITK original."""
        return self._image

    @property
    def array(self):
        """Array numpy con forma (nz, ny, nx) y valores en HU."""
        return self._array

    @property
    def shape(self):
        """Tupla (nz, ny, nx)."""
        return self._array.shape

    def slice_count(self, orientation):
        """Número de cortes de la orientación indicada."""
        return self.shape[ORIENTATIONS.index(orientation)]

    def slice_2d(self, orientation, index):
        """Devuelve (corte 2D float32, ancho_mm, alto_mm, flip_x) para la orientación.

        El ancho/alto en mm salen del spacing real (aspect ratio). El último
        valor, `flip_x`, indica si el corte se ha volteado horizontalmente; el
        visor lo usa para interpretar posiciones en mm (divisor del barrido).

        Convención de visualización anatómica (series axiales):
          * Axial:     sin cambios.
          * Coronal:   volteado verticalmente (cabeza arriba, +z en la parte superior).
          * Sagital:   volteado verticalmente (cabeza arriba) y en espejo
                       horizontal (petición del usuario).
        """
        if orientation == "axial":          # corte fijo en z
            width_mm, height_mm = self._phys_mm[2], self._phys_mm[1]
            flip_x = False
        elif orientation == "coronal":      # corte fijo en y
            width_mm, height_mm = self._phys_mm[2], self._phys_mm[0]
            flip_x = False
        else:                               # sagital: corte fijo en x
            width_mm, height_mm = self._phys_mm[1], self._phys_mm[0]
            flip_x = True
        data = _slice_2d_array(self._array, orientation, index)
        return data, float(width_mm), float(height_mm), bool(flip_x)

    def coverage_slice_2d(self, orientation, index):
        """Corte 2D (bool) de la máscara de cobertura, alineado con slice_2d.

        Devuelve None si el volumen no tiene máscara de cobertura.
        """
        if self._coverage_array is None:
            return None
        return _slice_2d_array(self._coverage_array, orientation, index).astype(bool)


def _slice_2d_array(arr, orientation, index):
    """Extrae el corte 2D de un array 3D (z, y, x) con la misma convención que
    CTVolume.slice_2d (volteos anatómicos incluidos)."""
    if orientation == "axial":
        return np.ascontiguousarray(arr[index, :, :])
    if orientation == "coronal":
        return np.ascontiguousarray(arr[:, index, :][::-1, :])
    return np.ascontiguousarray(arr[:, :, index][::-1, ::-1])


def list_series(folder):
    """Detecta las series CT de una carpeta DICOM y devuelve una lista de SeriesInfo."""
    infos = []
    for series_uid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(folder):
        names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, series_uid)
        if not names:
            continue
        ds = pydicom.dcmread(names[0], force=True, stop_before_pixels=True)
        description = str(getattr(ds, "SeriesDescription", "CT"))
        frame_of_reference = str(getattr(ds, "FrameOfReferenceUID", ""))
        infos.append(SeriesInfo(series_uid, description, len(names), frame_of_reference))
    return infos


def load_volume(folder, info):
    """Carga la serie CT indicada por `info` y devuelve un CTVolume."""
    names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, info.series_uid)
    if not names:
        raise ValueError(f"No se encontraron cortes para la serie {info.series_uid}")
    image = sitk.ReadImage(names)
    return CTVolume(image, info)


def _fix_transfer_syntax(ds):
    """Completa la metainformación DICOM que falta en `file_meta`.

    Algunos exportadores (p. ej. Eclipse) omiten el preámbulo 'DICM' y toda la
    metainformación (0002,...). Sin el Transfer Syntax UID pydicom no puede
    decodificar el PixelData; sin los campos de media storage, otras librerías
    rechazan el Dataset. Los valores se reconstruyen a partir de las banderas
    que pydicom dedujo al leer y de los elementos del propio Dataset.
    """
    fm = ds.file_meta
    if "TransferSyntaxUID" not in fm:
        fm.TransferSyntaxUID = (
            pydicom.uid.ImplicitVRLittleEndian
            if ds.is_implicit_VR
            else pydicom.uid.ExplicitVRLittleEndian
        )
    if "FileMetaInformationVersion" not in fm:
        fm.FileMetaInformationVersion = b"\x00\x01"
    if "ImplementationClassUID" not in fm:
        fm.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"
    for src, dst in (
        ("SOPClassUID", "MediaStorageSOPClassUID"),
        ("SOPInstanceUID", "MediaStorageSOPInstanceUID"),
    ):
        if dst not in fm and getattr(ds, src, None):
            setattr(fm, dst, getattr(ds, src))
    return ds


class SpatialRegistration:
    """Objeto de registro espacial DICOM.

    El objeto puede contener una entrada por serie (RegistrationSequence). Cada
    entrada lleva el Frame of Reference de una serie y su matriz 4x4. La serie
    base es la que tiene matriz identidad; el resto se registran contra ella.
    """

    def __init__(self, path):
        self.path = path
        ds = _fix_transfer_syntax(pydicom.dcmread(path, force=True))

        items = []
        for reg_item in ds.RegistrationSequence:
            source_for = str(reg_item.FrameOfReferenceUID)
            for matrix_reg in reg_item.MatrixRegistrationSequence:
                for matrix_item in matrix_reg.MatrixSequence:
                    matrix = np.asarray(
                        matrix_item.FrameOfReferenceTransformationMatrix, dtype=float
                    ).reshape(4, 4)
                    items.append((source_for, matrix))

        base = next((src for src, mat in items if np.allclose(mat, np.eye(4))), None)
        self.base_for = base if base is not None else str(ds.RegistrationSequence[0].FrameOfReferenceUID)
        self.items = items

    def mapping_secondary_to_primary(self, primary_for, secondary_for):
        """Devuelve (matriz 4x4 secundaria->primaria, tipo 'directa'|'inversa').

        La matriz almacenada mapea una serie hacia la base. Según cómo se
        elijan las series se usa directamente o su inversa.
        """
        for source_for, matrix in self.items:
            if source_for == secondary_for and self.base_for == primary_for:
                return matrix.copy(), "directa"
        for source_for, matrix in self.items:
            if source_for == primary_for and self.base_for == secondary_for:
                return np.linalg.inv(matrix), "inversa"
        raise ValueError(
            "El objeto de registro no relaciona las dos series elegidas "
            f"(base: {self.base_for})."
        )


def rigid_resample(moving_image, matrix_sec_to_pri, reference_image, default_value=0.0):
    """Remuestrea `moving_image` sobre la rejilla física de `reference_image`.

    matrix_sec_to_pri es la matriz 4x4 (en mm de paciente) que lleva las
    coordenadas de la imagen móvil a las de la referencia.

    Nota crítica de SimpleITK: Resample interpola hacia atrás (backward); para
    cada vóxel de salida toma su punto físico en la rejilla de referencia y lo
    transforma con la INVERSA de la transformación dada. Por eso aquí se
    construye la transformación primaria->secundaria como inv(matrix_sec_to_pri).
    """
    inverse = np.linalg.inv(matrix_sec_to_pri)
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(inverse[:3, :3].ravel().tolist())
    transform.SetTranslation(inverse[:3, 3].tolist())
    return sitk.Resample(
        moving_image,
        reference_image,
        transform,
        sitk.sitkLinear,
        float(default_value),
        moving_image.GetPixelID(),
    )


def rigid_resample_masked(moving_image, matrix_sec_to_pri, reference_image,
                          default_value=0.0):
    """Como rigid_resample pero además devuelve una máscara de cobertura.

    Devuelve (imagen_remuestreada, máscara). La máscara (sitkUInt8) vale 1
    donde la imagen móvil tiene datos tras la transformación y 0 en el relleno
    exterior (`default_value`). Se obtiene remuestreando un volumen de unos con
    vecino más próximo, para que el borde quede nítido.
    """
    inverse = np.linalg.inv(matrix_sec_to_pri)
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(inverse[:3, :3].ravel().tolist())
    transform.SetTranslation(inverse[:3, 3].tolist())
    ones = sitk.GetImageFromArray(
        np.ones(moving_image.GetSize()[::-1], dtype=np.uint8)
    )
    ones.CopyInformation(moving_image)
    mask = sitk.Resample(
        ones, reference_image, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
    )
    resampled = sitk.Resample(
        moving_image,
        reference_image,
        transform,
        sitk.sitkLinear,
        float(default_value),
        moving_image.GetPixelID(),
    )
    return resampled, mask


def compute_window(volumes, lo=0.5, hi=99.5):
    """Ventana común de visualización (vmin, vmax) a partir de percentiles."""
    lo_values = min(np.percentile(v.array, lo) for v in volumes)
    hi_values = max(np.percentile(v.array, hi) for v in volumes)
    return float(lo_values), float(hi_values)


def _normalize(gray, vmin, vmax):
    """Normaliza un corte al rango [0,1] usando la ventana común."""
    return np.clip((gray - vmin) / (vmax - vmin), 0.0, 1.0)


def _gray_rgb(gray_norm):
    """Convierte una imagen normalizada [0,1] en RGB (uint8) en escala de grises."""
    g = (gray_norm * 255.0).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def render_fusion(primary_slice, secondary_slice, mode, vmin, vmax,
                  alpha=0.5, tile=32, divider_mm=None, phys_width_mm=None,
                  flip_x=False, checker_offset=(0, 0), coverage_mask=None):
    """Combina el corte de la primaria con el de la secundaria según el modo.

    Devuelve un array uint8 de forma (H, W, 3) listo para dibujar.
    `secondary_slice` es el corte registrado salvo en MODE_ORIGINAL, donde el
    llamador debe pasar el corte de la secundaria sin transformar.
    `flip_x` indica que el corte está volteado horizontalmente y sirve para
    interpretar la posición del divisor (en mm) en el modo barrido.
    `checker_offset` es el desplazamiento (px) del patrón del tablero, lo que
    permite desplazarlo interactivamente sin cambiar su tamaño.
    `coverage_mask` es un array bool (H, W) que vale 1 donde la secundaria
    tiene datos. En las zonas con 0 (relleno exterior del remuestreo) se
    muestra la primaria para no pintar el borde artificial del registro.
    """
    p = _normalize(primary_slice, vmin, vmax)
    s = _normalize(secondary_slice, vmin, vmax)
    height, width = p.shape

    if mode == MODE_PRIMARY:
        return _gray_rgb(p)
    if mode == MODE_SECONDARY:
        out = _gray_rgb(s)
    elif mode == MODE_ORIGINAL:
        out = _gray_rgb(s)
    elif mode == MODE_BLEND:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        out = _gray_rgb(p * (1.0 - alpha) + s * alpha)
    elif mode == MODE_FALSE_COLOR:
        # Primaria en rosa (rojo+azul) y secundaria en verde.
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[..., 0] = (p * 255.0).astype(np.uint8)
        out[..., 1] = (s * 255.0).astype(np.uint8)
        out[..., 2] = (p * 255.0).astype(np.uint8)
    elif mode == MODE_CHECKERBOARD:
        tile = max(1, int(tile))
        # El desplazamiento se normaliza al periodo del patrón (2*tile) para
        # manejar valores negativos con la división entera de numpy.
        ox = int(checker_offset[0]) % (2 * tile)
        oy = int(checker_offset[1]) % (2 * tile)
        rows, cols = np.indices((height, width))
        cmask = ((rows + oy) // tile + (cols + ox) // tile) % 2 == 0
        out = _gray_rgb(np.where(cmask, p, s))
    elif mode == MODE_DIVIDER:
        # El divisor se expresa en mm y se convierte a columna de píxel,
        # invirtiendo la escala si el corte está volteado horizontalmente.
        if divider_mm is None or phys_width_mm is None:
            divider_mm = 0.5 * (phys_width_mm or width)
        fraction = np.clip(divider_mm / phys_width_mm, 0.0, 1.0)
        if flip_x:
            fraction = 1.0 - fraction
        col = int(np.clip(round(fraction * (width - 1)), 0, width - 1))
        dmask = np.arange(width) < col
        out = _gray_rgb(np.where(dmask, p, s))
    else:
        raise ValueError(f"Modo de fusión desconocido: {mode}")

    if coverage_mask is not None:
        m = np.asarray(coverage_mask, dtype=bool)
        if m.shape != (height, width):
            raise ValueError(
                f"coverage_mask con forma {m.shape}; se esperaba {(height, width)}"
            )
        out = np.where(m[..., None], out, _gray_rgb(p))
    return out


# ---------------------------------------------------------------------------
# Estructuras (RTSTRUCT)
# ---------------------------------------------------------------------------
def find_structure_set(folder, frame_of_reference):
    """Busca en `folder` un RTSTRUCT cuyo Frame of Reference coincide.

    Devuelve la ruta del primer archivo que cumple la condición o None si no
    se encuentra ninguno.
    """
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - archivo no legible, se ignora
            continue
        if str(getattr(ds, "Modality", "")) != "RTSTRUCT":
            continue
        try:
            for ref in ds.ReferencedFrameOfReferenceSequence:
                if str(ref.FrameOfReferenceUID) == frame_of_reference:
                    return path
        except (AttributeError, ValueError):
            continue
    return None


def _fill_polygon(slice_mask, rows, cols):
    """Rellena el polígono (rows, cols) dentro de slice_mask (bool 2D).

    Usa ImageDraw de Pillow (relleno por escaneo en C, muy rápido) y cae a
    scikit-image si Pillow no estuviera disponible.
    """
    if len(rows) < 3:
        return
    try:
        from PIL import Image, ImageDraw
        h, w = slice_mask.shape
        r = np.rint(rows).astype(np.int32)
        c = np.rint(cols).astype(np.int32)
        img = Image.new("1", (w, h), 0)
        ImageDraw.Draw(img).polygon(list(zip(c.tolist(), r.tolist())), fill=1)
        slice_mask |= np.asarray(img, dtype=bool)
    except ImportError:
        from skimage.draw import polygon as _sk_polygon
        rr, cc = _sk_polygon(rows, cols, shape=slice_mask.shape)
        slice_mask[rr, cc] = True


# Tipo DICOM (RTROIInterpretedType) del contorno externo del paciente.
ROI_TYPE_EXTERNAL = "EXTERNAL"

# Dos contornos están en el mismo plano si distan menos de esto (en cortes).
_SAME_PLANE_TOL = 0.05
# Un contorno dentro de otro con menos de este grosor medio de pared (en
# píxeles) es el mismo contorno repetido, no un agujero.
_MIN_WALL_PX = 0.25


def _roi_types(ds):
    """{número de ROI: tipo} según la RTROIObservationsSequence del RTSTRUCT.

    El tipo dice qué es cada estructura (EXTERNAL, ORGAN, PTV...). DICOM
    permite dejarlo vacío, así que puede faltar.
    """
    types = {}
    for obs in ds.get("RTROIObservationsSequence") or []:
        number = obs.get("ReferencedROINumber")
        kind = str(obs.get("RTROIInterpretedType") or "").strip().upper()
        if number is None or not kind:
            continue
        number = int(number)
        if types.get(number) != ROI_TYPE_EXTERNAL:
            types[number] = kind
    return types


def _polygon_inside(inner, outer):
    """True si el polígono `inner` está entero dentro de `outer` (par-impar).

    Los vértices se acercan un 1 % a su centro para que un agujero que toca el
    borde, o que comparte un tramo con él, también cuente como interior.
    """
    pts = inner + 0.01 * (inner.mean(axis=0) - inner)
    x, y = pts[:, :1], pts[:, 1:]
    x1, y1 = outer[:, 0], outer[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    crosses = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cut = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return bool(np.all(np.sum(crosses & (x < x_cut), axis=1) % 2 == 1))


def _contour_trees(polygons):
    """Agrupa los contornos de un mismo plano según cuál contiene a cuál.

    Devuelve una lista de grupos; cada grupo es una lista de (polígono, nivel)
    de fuera a dentro: nivel 0 es el contorno exterior, 1 un agujero, 2 una
    isla dentro del agujero, etc. DICOM no aclara qué significa un contorno
    suelto dentro de otro, pero es como la mayoría de los planificadores
    escriben los agujeros. Los contornos que solo se solapan en parte no forman
    agujero, y los repetidos se descartan.
    """
    n = len(polygons)
    if n == 1:
        return [[(polygons[0], 0)]]
    steps = [np.roll(p, -1, axis=0) - p for p in polygons]
    area = np.array([0.5 * abs(np.sum(p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]))
                     for p, d in zip(polygons, steps)])
    perimeter = np.array([np.sum(np.hypot(d[:, 0], d[:, 1])) for d in steps])
    low = np.array([p.min(axis=0) for p in polygons])
    high = np.array([p.max(axis=0) for p in polygons])
    order = np.argsort(-area, kind="stable")      # de mayor a menor
    level = [0] * n
    root = list(range(n))
    trees = {}
    for pos, i in enumerate(order):
        bigger = order[:pos]
        candidates = bigger[
            np.all(low[bigger] <= low[i] + 0.05, axis=1)
            & np.all(high[bigger] >= high[i] - 0.05, axis=1)
        ]
        # El contenedor inmediato es el más pequeño de los que lo contienen.
        for j in candidates[::-1]:
            if _polygon_inside(polygons[i], polygons[j]):
                level[i] = level[j] + 1
                root[i] = root[j]
                break
        else:
            j = None
        if j is not None and area[j] - area[i] <= _MIN_WALL_PX * perimeter[j]:
            level[i] = level[j]                   # es el mismo contorno, repetido
            continue
        if level[i] % 2 and area[i] < 0.5:
            continue                              # agujero de menos de medio píxel
        trees.setdefault(root[i], []).append((polygons[i], level[i]))
    return [sorted(tree, key=lambda t: t[1]) for tree in trees.values()]


def _fill_plane(slice_mask, polygons):
    """Rellena en `slice_mask` los contornos de un plano, con sus agujeros.

    `polygons` son arrays (n, 2) con columnas (columna, fila) en píxeles.
    """
    for tree in _contour_trees(polygons):
        if len(tree) == 1:
            polygon = tree[0][0]
            _fill_polygon(slice_mask, polygon[:, 1], polygon[:, 0])
            continue
        region = np.zeros_like(slice_mask)
        for polygon, level in tree:
            part = np.zeros_like(slice_mask)
            _fill_polygon(part, polygon[:, 1], polygon[:, 0])
            if level % 2:
                region &= ~part
            else:
                region |= part
        slice_mask |= region


class RTStructureSet:
    """Estructuras (ROIs) de un archivo RTSTRUCT, rasterizadas sobre el primario.

    Cada ROI se convierte en una máscara 3D bool sobre la rejilla del volumen de
    referencia (el CT primario), alineada con `CTVolume.slice_2d`. Las máscaras
    permiten renderizar relleno y contorno en cualquier orientación y corte sin
    tener que recortar polígonos por plano.
    """

    def __init__(self, path, reference_volume, progress_cb=None):
        self.path = path
        self.names = []      # nombre legible de cada ROI
        self.types = []      # tipo DICOM de cada ROI ("EXTERNAL", "ORGAN"... o "")
        self.colors = []     # lista [r, g, b] 0-255
        self._masks = []     # arrays bool 3D (nz, ny, nx)
        self._world_to_index = self._make_world_to_index(reference_volume.image)

        ds = _fix_transfer_syntax(pydicom.dcmread(path, force=True))
        if str(getattr(ds, "Modality", "")) != "RTSTRUCT":
            raise ValueError("El archivo no es un RTSTRUCT (Modality != RTSTRUCT).")

        rois = {
            int(ss.ROINumber): str(ss.ROIName)
            for ss in ds.StructureSetROISequence
        }
        types = _roi_types(ds)
        rc_by_roi = {}
        for rc in ds.ROIContourSequence:
            roi = int(rc.ReferencedROINumber)
            color = [int(c) for c in rc.ROIDisplayColor[:3]]
            contours = [
                np.asarray(c.ContourData, dtype=float).reshape(-1, 3)
                for c in rc.ContourSequence
            ]
            rc_by_roi[roi] = (color, contours)

        # Se preserva el orden del StructureSetROISequence.
        total_rois = max(len(ds.StructureSetROISequence), 1)
        for idx, ss in enumerate(ds.StructureSetROISequence):
            if progress_cb is not None:
                progress_cb(100.0 * idx / total_rois,
                            f"Rasterizando {rois.get(int(ss.ROINumber), '?')}...")
            roi = int(ss.ROINumber)
            if roi not in rc_by_roi:
                continue
            color, contours = rc_by_roi[roi]
            mask = self._rasterize(contours, reference_volume.shape)
            self.names.append(rois[roi])
            self.types.append(types.get(roi, ""))
            self.colors.append(color)
            self._masks.append(mask)

    @property
    def masks(self):
        """Lista de máscaras 3D bool, una por estructura."""
        return self._masks

    @property
    def count(self):
        return len(self.names)

    @property
    def external_indices(self):
        """Índices de las estructuras marcadas como contorno externo del paciente."""
        return [i for i, kind in enumerate(self.types) if kind == ROI_TYPE_EXTERNAL]

    def mask_2d(self, si, orientation, index):
        """Corte 2D bool de la estructura `si`, alineado con CTVolume.slice_2d."""
        return _slice_2d_array(self._masks[si], orientation, index)

    @staticmethod
    def _make_world_to_index(image):
        """Función que convierte puntos físicos (mm) a índice continuo (z, y, x)."""
        direction = np.asarray(image.GetDirection(), dtype=float).reshape(3, 3)
        spacing = np.asarray(image.GetSpacing(), dtype=float)
        origin = np.asarray(image.GetOrigin(), dtype=float)
        inv_direction = np.linalg.inv(direction)

        def to_index(points):
            pts = np.asarray(points, dtype=float)
            scaled = (pts - origin) / spacing      # por coordenada (x, y, z)
            return scaled @ inv_direction.T        # inv(direction) @ scaled
        return to_index

    def _rasterize(self, contours, shape):
        """Construye la máscara 3D de una estructura a partir de sus contornos.

        Dentro de un mismo plano se respetan los agujeros (`_fill_plane`). Los
        contornos de planos distintos que caen en el mismo corte se unen.
        """
        mask = np.zeros(shape, dtype=bool)
        flat = []                                  # (z continua, polígono)
        for pts in contours:
            pts = np.asarray(pts, dtype=float)
            if pts.shape[0] < 3:
                continue
            idx = self._world_to_index(pts)        # columnas (x, y, z)
            flat.append((float(np.mean(idx[:, 2])), idx[:, :2]))
        flat.sort(key=lambda c: c[0])
        planes = []                                # [z de cada contorno, polígonos]
        for z, polygon in flat:
            if planes and z - planes[-1][0][-1] <= _SAME_PLANE_TOL:
                planes[-1][0].append(z)
                planes[-1][1].append(polygon)
            else:
                planes.append(([z], [polygon]))
        for zs, polygons in planes:
            k = int(round(float(np.mean(zs))))
            if 0 <= k < shape[0]:
                _fill_plane(mask[k], polygons)
        return mask


def _mask_outline(mask):
    """Borde de 1 px (interior) de una máscara 2D bool."""
    eroded = mask.copy()
    eroded[1:, :] &= mask[:-1, :]
    eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    return mask & ~eroded


def render_structure_overlay(masks, colors, opacities, visibles, orientation, index):
    """Compone el overlay RGBA de las estructuras para el corte (orientation, index).

    Por cada estructura visible: relleno semitransparente con opacidad `o`
    (0 = solo contorno, 1 = relleno sólido) y contorno sólido de 1 px en su
    color. Devuelve (H, W, 4) uint8 o None si no hay nada que pintar.
    """
    rgb = None
    alpha = None
    for si, mask3d in enumerate(masks):
        if not visibles[si]:
            continue
        m = _slice_2d_array(mask3d, orientation, index)
        if rgb is None:
            rgb = np.zeros((m.shape[0], m.shape[1], 3), dtype=np.uint8)
            alpha = np.zeros(m.shape, dtype=np.uint8)
        color = tuple(int(c) for c in colors[si][:3])
        op = float(np.clip(opacities[si], 0.0, 1.0))
        if op > 0.0:
            ys, xs = np.nonzero(m)
            rgb[ys, xs] = color
            a255 = int(round(op * 255))
            alpha[ys, xs] = np.maximum(alpha[ys, xs], a255)
        outline = _mask_outline(m)
        if outline.any():
            ys, xs = np.nonzero(outline)
            rgb[ys, xs] = color
            alpha[ys, xs] = 255
    if rgb is None:
        return None
    return np.dstack([rgb, alpha])


# ---------------------------------------------------------------------------
# Dosis (RTDOSE) y suma voxelizada
# ---------------------------------------------------------------------------
def find_dose_files(folder):
    """Devuelve las rutas de los archivos RTDOSE de una carpeta (o [])."""
    if not os.path.isdir(folder):
        return []
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - archivo no legible, se ignora
            continue
        if str(getattr(ds, "Modality", "")) == "RTDOSE":
            found.append(path)
    return found


def find_rtplans(folder):
    """Devuelve las rutas de los archivos RTPLAN de una carpeta (o [])."""
    if not os.path.isdir(folder):
        return []
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - archivo no legible, se ignora
            continue
        if str(getattr(ds, "Modality", "")) == "RTPLAN":
            found.append(path)
    return found


def _plan_fractions(ds):
    """Número de fracciones planificadas de un RTPLAN (o None)."""
    for fg in ds.get("FractionGroupSequence") or []:
        n = fg.get("NumberOfFractionsPlanned")
        if n is not None:
            return int(n)
    return None


def referenced_plan_uid(dose_path):
    """UID del RTPLAN referenciado por un RTDOSE (o "" si no lo tiene)."""
    try:
        ds = pydicom.dcmread(dose_path, force=True, stop_before_pixels=True)
    except Exception:  # noqa: BLE001
        return ""
    for ref in ds.get("ReferencedRTPlanSequence") or []:
        uid = str(ref.get("ReferencedSOPInstanceUID", ""))
        if uid:
            return uid
    return ""


def plan_uids_for_rtdoses(folder):
    """UIDs de RTPLAN referenciados por los RTDOSE de ``folder`` (lista, en orden).

    Devuelve la lista de ``ReferencedRTPlanSequence`` (UIDs) de todos los RTDOSE
    legibles de la carpeta. Sirve para vincular un plan previo a sus dosis sin
    depender del FrameOfReferenceUID (varios planes pueden compartirlo).
    """
    uids = []
    for path in find_dose_files(folder):
        ref = referenced_plan_uid(path)
        if ref and ref not in uids:
            uids.append(ref)
    return uids


def find_fractions_for_dose(dose_path, folder):
    """N de fracciones del plan asociado a un RTDOSE, o None si no se puede.

    Empareja `ReferencedRTPlanSequence` con el SOPInstanceUID de un RTPLAN de
    `folder`; si no hay referencia y solo existe un RTPLAN, usa ese.
    """
    ref_uid = referenced_plan_uid(dose_path)
    matched = None
    for path in find_rtplans(folder):
        try:
            pds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            continue
        if ref_uid and str(pds.get("SOPInstanceUID", "")) == ref_uid:
            matched = pds
            break
    if matched is None and not ref_uid and len(find_rtplans(folder)) == 1:
        try:
            matched = pydicom.dcmread(find_rtplans(folder)[0], force=True,
                                      stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            matched = None
    return _plan_fractions(matched) if matched is not None else None


def _plan_prescription_gy(ds):
    """Dosis total de prescripción (Gy) de un RTPLAN (o None si no consta).

    Busca en DoseReferenceSequence (TARGET) y, como respaldo, en la
    ReferencedDoseReferenceSequence de cada FractionGroup. El estándar DICOM
    define TargetPrescriptionDose en cGy; sin embargo, algunos exportadores
    guardan Gy directamente. Si el valor interpretado como cGy fuera absurdo
    (< 1 Gy) pero el número crudo plausible en Gy (>= 1), se toma como Gy.
    """
    raw = None
    for ref in ds.get("DoseReferenceSequence") or []:
        if str(ref.get("DoseReferenceType", "")) != "TARGET":
            continue
        val = ref.get("TargetPrescriptionDose")
        if val is not None:
            raw = float(val) if raw is None else max(raw, float(val))
    for fg in ds.get("FractionGroupSequence") or []:
        for ref in fg.get("ReferencedDoseReferenceSequence") or []:
            val = ref.get("TargetPrescriptionDose")
            if val is not None:
                raw = float(val) if raw is None else max(raw, float(val))
    if raw is None:
        return None
    gy = raw / 100.0          # interpretación estándar: cGy -> Gy
    if gy < 1.0 and raw >= 1.0:  # exportador que guardó Gy directamente
        return raw
    return gy


def plan_fractions_map(folder):
    """{SOPInstanceUID de RTPLAN: N fracciones} de una carpeta, en una pasada.

    Evita releer todos los RTPLAN por cada RTDOSE; el mapa se construye una vez
    por carpeta y se consulta por el UID que referencia cada dosis.
    """
    out = {}
    for path in find_rtplans(folder):
        try:
            pds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - plan ilegible, se omite
            continue
        n = _plan_fractions(pds)
        uid = str(pds.get("SOPInstanceUID", ""))
        if n is not None and uid:
            out[uid] = int(n)
    return out


def plan_info_map(folder):
    """{SOPInstanceUID de RTPLAN: (N fracciones, dosis de prescripción Gy)}.

    Construye el mapa en una sola pasada por carpeta (igual que
    `plan_fractions_map`), añadiendo la dosis total de prescripción cuando el
    RTPLAN la declara (None si no se puede obtener).
    """
    out = {}
    for path in find_rtplans(folder):
        try:
            pds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - plan ilegible, se omite
            continue
        uid = str(pds.get("SOPInstanceUID", ""))
        if not uid:
            continue
        out[uid] = (_plan_fractions(pds), _plan_prescription_gy(pds))
    return out


def extract_patient_metadata(rtplan_paths):
    """Extrae filiación del paciente y datos de planes desde RTPLAN DICOM.

    Devuelve un dict con:
      - ``patient_name``: nombre del paciente.
      - ``patient_id``: historia clínica / ID.
      - ``plan_date``: fecha más reciente de alguno de los planes (str ``YYYYMMDD``
        o ``""`` si no se encuentra).
      - ``plans``: lista de dicts con ``uid``, ``date`` y ``name`` de cada plan.
    """
    result = {"patient_name": "", "patient_id": "", "plan_date": "", "plans": []}
    for path in rtplan_paths:
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            continue
        if not result["patient_name"]:
            result["patient_name"] = str(getattr(ds, "PatientName", "")).strip()
        if not result["patient_id"]:
            result["patient_id"] = str(getattr(ds, "PatientID", "")).strip()
        plan_date = str(getattr(ds, "RTPlanDate", "")
                         or getattr(ds, "StudyDate", "")).strip()
        uid = str(getattr(ds, "SOPInstanceUID", "")).strip()
        plan_name = str(getattr(ds, "RTPlanName", "")).strip()
        result["plans"].append({"uid": uid, "date": plan_date, "name": plan_name})
        if plan_date and (not result["plan_date"] or plan_date > result["plan_date"]):
            result["plan_date"] = plan_date
    return result


def dicom_patient_id(path):
    """PatientID de un archivo DICOM ("" si no se puede leer)."""
    try:
        ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
    except Exception:  # noqa: BLE001
        return ""
    return str(getattr(ds, "PatientID", "") or "").strip()


def series_patient_id(folder, info):
    """PatientID de una serie CT (leído de su primer corte)."""
    try:
        names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, info.series_uid)
    except Exception:  # noqa: BLE001
        return ""
    return dicom_patient_id(names[0]) if names else ""


# ---------------------------------------------------------------------------
# Tratamientos que no se pueden separar (esto sí impide registrar).
# ---------------------------------------------------------------------------

def same_folder(a, b):
    """True si dos rutas llevan a la misma carpeta, aunque se escriban distinto."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return (os.path.normcase(os.path.realpath(a))
                == os.path.normcase(os.path.realpath(b)))


def _dose_identifiers(folder):
    """[(archivo, UID del RTPLAN, UID del RTDOSE)] de los RTDOSE de una carpeta."""
    out = []
    for path in find_dose_files(folder):
        try:
            ds = pydicom.dcmread(path, force=True, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 - archivo no legible, se ignora
            continue
        plan = next(
            (str(ref.get("ReferencedSOPInstanceUID", ""))
             for ref in ds.get("ReferencedRTPlanSequence") or []), "")
        out.append((os.path.basename(path), plan, str(ds.get("SOPInstanceUID", ""))))
    return out


def repeated_treatment_error(treatments):
    """Por qué dos tratamientos no se pueden separar ("" si no hay problema).

    `treatments` es una lista de (nombre, carpeta) con el CT primario en primer
    lugar. Cada dosis se asigna a un tratamiento según la carpeta en la que
    está, así que con la misma carpeta, o con el mismo plan copiado en dos, el
    programa no sabría qué dosis mover con cada matriz y la suma saldría mal
    con apariencia normal.
    """
    for i, (name_a, folder_a) in enumerate(treatments):
        for name_b, folder_b in treatments[i + 1:]:
            if not same_folder(folder_a, folder_b):
                continue
            if i == 0:
                fix = (
                    "• Si todos los planes están calculados sobre el mismo CT, marca "
                    "«Modo un solo CT (Planes sobre la misma imagen)».\n"
                    "• Si en esa carpeta hay dos tratamientos con CT distintos, separa "
                    "los archivos de cada uno en su propia carpeta."
                )
            else:
                fix = (
                    "• Si son planes del mismo tratamiento anterior, deja un solo CT "
                    "previo: el programa suma todos los planes de su carpeta.\n"
                    "• Si son tratamientos distintos, separa los archivos de cada uno "
                    "en su propia carpeta, con su CT."
                )
            return (
                f"{name_a} y {name_b} apuntan a la misma carpeta:\n{folder_a}\n\n"
                "Así no se puede saber qué dosis es de cada tratamiento, y no se ha "
                f"registrado nada.\n\n{fix}"
            )
    seen = {}   # UID -> (tratamiento, archivo)
    for name, folder in treatments:
        own = {}
        for file_name, plan_uid, dose_uid in _dose_identifiers(folder):
            for uid in (plan_uid, dose_uid):
                if uid:
                    own.setdefault(uid, (name, file_name))
        for uid, (_, file_name) in own.items():
            if uid in seen:
                other, other_file = seen[uid]
                return (
                    "La dosis de un mismo plan está en dos tratamientos:\n"
                    f"• {other}: {other_file}\n• {name}: {file_name}\n\n"
                    "Se sumaría dos veces y se movería con una matriz que no le "
                    "corresponde, así que no se ha registrado nada.\n\n"
                    "Deja en cada carpeta solo los archivos de su tratamiento."
                )
        seen.update(own)
    return ""


# ---------------------------------------------------------------------------
# Comprobaciones de los datos antes de sumar (solo avisan, nunca bloquean).
# ---------------------------------------------------------------------------

def role_label(role):
    """Nombre visible de un rol de plan.

    El identificador interno del plan actual es "primaria" (se conserva en
    los proyectos guardados), pero se muestra como "primario" porque
    acompaña a "plan".
    """
    return "primario" if role == "primaria" else str(role)


def plan_label(role):
    """Texto "Plan primario" / "Plan Previo 1" para mensajes e informes."""
    return f"Plan {role_label(role)}"


_FRACTION_DOSE_TYPES = ("FRACTION", "FRACTION_SESSION", "BEAM_SESSION", "BRACHY_SESSION")
_MULTI_PLAN_DOSE_TYPES = ("MULTI_PLAN", "PLAN_OVERVIEW")


def dose_summation_warnings(records):
    """Avisos sobre el tipo de dosis (DoseSummationType) de cada plan.

    `records` es una lista de dicts con ``role``, ``uid``, ``file`` y
    ``summation_type``. Se agrupan por plan porque el programa suma todos los
    RTDOSE de un mismo plan: mezclar la dosis del plan completo con la de sus
    haces, o tener dos dosis completas del mismo plan, la cuenta dos veces.
    """
    by_plan = {}
    for rec in records:
        key = (rec.get("role", "?"), rec.get("uid", ""))
        by_plan.setdefault(key, []).append(rec)
    warnings = []
    for (role, _uid), recs in by_plan.items():
        label = plan_label(role)
        types = [r.get("summation_type") or "" for r in recs]
        files = {t: [r.get("file", "?") for r in recs if (r.get("summation_type") or "") == t]
                 for t in set(types)}
        n_plan = types.count("PLAN")
        if n_plan > 1:
            warnings.append(
                f"{label}: hay {n_plan} RTDOSE de tipo PLAN (dosis del plan completo) "
                f"y se han sumado todos ({', '.join(files['PLAN'])}). Si son la misma "
                "dosis exportada dos veces, se está contando el doble."
            )
        if n_plan >= 1 and "BEAM" in types:
            warnings.append(
                f"{label}: se han sumado la dosis del plan completo (PLAN) y "
                f"{types.count('BEAM')} dosis por haz (BEAM). La dosis de los haces "
                "ya está incluida en la del plan: posible dosis contada dos veces."
            )
        elif "BEAM" in types and len(set(types)) == 1:
            warnings.append(
                f"{label}: la dosis se ha formado sumando {types.count('BEAM')} "
                "dosis por haz (BEAM). Comprueba que están todos los haces del plan."
            )
        for t in _FRACTION_DOSE_TYPES:
            if t in files:
                warnings.append(
                    f"{label}: {', '.join(files[t])} es dosis de una sola fracción o "
                    f"sesión ({t}), no la dosis total del plan."
                )
        for t in _MULTI_PLAN_DOSE_TYPES:
            if t in files:
                warnings.append(
                    f"{label}: {', '.join(files[t])} es la suma de varios planes ({t}). "
                    "Si los planes individuales también están cargados, se cuentan "
                    "dos veces."
                )
        known = {"", "PLAN", "BEAM"} | set(_FRACTION_DOSE_TYPES) | set(_MULTI_PLAN_DOSE_TYPES)
        for t in sorted(set(types) - known):
            warnings.append(
                f"{label}: {', '.join(files[t])} tiene un tipo de dosis poco habitual "
                f"({t}). Comprueba que es la dosis total del plan."
            )
    return warnings


def dose_units_warnings(records):
    """Avisos para RTDOSE cuyas unidades no son Gy ni cGy (p. ej. RELATIVE)."""
    warnings = []
    for rec in records:
        units = (rec.get("units") or "").upper()
        if units not in ("GY", "CGY"):
            warnings.append(
                f"{rec.get('file', '?')} (plan {role_label(rec.get('role', '?'))}): unidades de "
                f"dosis '{units or 'sin indicar'}' (no son Gy ni cGy). Se han tratado "
                "como Gy."
            )
    return warnings


def patient_id_warnings(sources):
    """Aviso si los datos cargados no son todos del mismo paciente.

    `sources` es una lista de (descripción, PatientID). Los ID vacíos se
    ignoran. Devuelve una lista con un aviso o vacía.
    """
    by_id = {}
    for label, pid in sources:
        if pid:
            by_id.setdefault(pid, []).append(label)
    if len(by_id) <= 1:
        return []
    parts = [f"ID {pid}: {', '.join(labels)}" for pid, labels in by_id.items()]
    return [
        "Los datos cargados no tienen todos el mismo ID de paciente:\n    "
        + "\n    ".join(parts)
    ]


def external_contour_warnings(structures):
    """Aviso si ninguna estructura está marcada como contorno externo.

    `structures` es el `RTStructureSet` cargado (o None).
    """
    if structures is None or not structures.count or structures.external_indices:
        return []
    return [
        "El RTSTRUCT no marca ninguna estructura como contorno externo del paciente "
        "(tipo EXTERNAL), así que el programa no puede ponerlo el último en la lista "
        "de prioridad. Comprueba que está por debajo de los órganos: si queda por "
        "encima, su α/β y su TRF sustituyen a los de ellos."
    ]


def missing_fractions_warnings(plan_groups):
    """Avisos para planes con dosis pero sin número de fracciones (N = 0)."""
    warnings = []
    for group in plan_groups:
        if group.get("images") and int(group.get("n") or 0) <= 0:
            warnings.append(
                f"{plan_label(group.get('role', '?'))}: no tiene número de fracciones (N = 0), "
                "así que no se incluye en la BED/EQD2 (sí en la dosis física). "
                "Edítalo en la pestaña 'Plan / Fraccionamiento'."
            )
    return warnings


class DoseVolume:
    """Volumen de dosis 3D de un RTDOSE, en Gy y con geometría física.

    SimpleITK lee el RTDOSE directamente conservando la misma convención que
    las series CT (orientación, spacing y origen). Los valores crudos se
    multiplican por `DoseGridScaling` y, si vienen en cGy, se normalizan a Gy.
    """

    def __init__(self, path):
        ds = _fix_transfer_syntax(pydicom.dcmread(path, force=True))
        if str(getattr(ds, "Modality", "")) != "RTDOSE":
            raise ValueError(f"{path} no es un RTDOSE (Modality != RTDOSE).")
        self.path = path
        self.frame_of_reference = str(getattr(ds, "FrameOfReferenceUID", ""))
        self.units = str(getattr(ds, "DoseUnits", "GY")).upper()
        # Tipo de dosis (PLAN, BEAM, FRACTION...) e identificación del paciente,
        # para las comprobaciones de los datos antes de sumar.
        self.summation_type = str(getattr(ds, "DoseSummationType", "") or "").strip().upper()
        self.patient_id = str(getattr(ds, "PatientID", "") or "").strip()
        scaling = float(getattr(ds, "DoseGridScaling", 1.0))
        raw = sitk.ReadImage(path)
        array = sitk.GetArrayFromImage(raw).astype(np.float32) * scaling
        if self.units == "CGY":
            array /= 100.0
        self._array = array
        self._image = sitk.GetImageFromArray(array)
        self._image.CopyInformation(raw)

    @property
    def image(self):
        """Imagen SimpleITK float32 con los valores de dosis en Gy."""
        return self._image

    @property
    def array(self):
        """Array numpy float32 (nz, ny, nx) con la dosis en Gy."""
        return self._array

    @property
    def shape(self):
        """Tupla (nz, ny, nx)."""
        return self._array.shape

    def slice_2d(self, orientation, index):
        """Corte 2D de dosis (Gy), con la misma convención que CTVolume.slice_2d."""
        return _slice_2d_array(self._array, orientation, index)

    def max_dose(self):
        """Máximo de dosis del volumen, en Gy."""
        return float(self._array.max())


def physical_bounds(image):
    """Caja envolvente física (mm) de una imagen SimpleITK.

    Devuelve (min_xyz, max_xyz), dos arrays de 3 elementos.
    """
    size = image.GetSize()
    lo = np.asarray(image.TransformIndexToPhysicalPoint((0, 0, 0)), dtype=float)
    hi = np.asarray(
        image.TransformIndexToPhysicalPoint((size[0] - 1, size[1] - 1, size[2] - 1)),
        dtype=float,
    )
    return np.minimum(lo, hi), np.maximum(lo, hi)


def box_overlap_frac(box_a, box_b):
    """Fracción del volumen de la caja A que cae dentro de la caja B (0-1)."""
    lo = np.maximum(box_a[0], box_b[0])
    hi = np.minimum(box_a[1], box_b[1])
    inter = float(np.clip(hi - lo, 0.0, None).prod())
    vol_a = float(np.prod(box_a[1] - box_a[0]))
    return inter / max(vol_a, 1e-12)


def world_mm_to_voxel(orientation, wx, wy, slice_index, image):
    """Índice de vóxel (z, y, x) de un punto (wx, wy) mm en un corte.

    Invierte la convención de `slice_2d` (volteos anatómicos incluidos) para la
    orientación dada. `slice_index` es el corte actual de esa orientación.
    """
    spacing = np.asarray(image.GetSpacing(), dtype=float)   # (x, y, z)
    shape = image.GetSize()                                  # (nx, ny, nz)
    if orientation == "axial":
        x = wx / spacing[0]
        y = wy / spacing[1]
        z = float(slice_index)
    elif orientation == "coronal":
        x = wx / spacing[0]
        y = float(slice_index)
        z = (shape[2] - 1) - wy / spacing[2]
    else:  # sagital: espejo horizontal y vertical
        x = float(slice_index)
        y = (shape[1] - 1) - wx / spacing[1]
        z = (shape[2] - 1) - wy / spacing[2]
    clamp = lambda v, hi: int(min(max(round(v), 0), hi))
    return (clamp(z, shape[2] - 1), clamp(y, shape[1] - 1), clamp(x, shape[0] - 1))


def voxel_to_world_mm(orientation, voxel, image):
    """(wx, wy) en mm del vóxel (z, y, x) dentro del corte de `orientation`."""
    z, y, x = voxel
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    shape = image.GetSize()
    if orientation == "axial":
        return float(x) * spacing[0], float(y) * spacing[1]
    if orientation == "coronal":
        return float(x) * spacing[0], float((shape[2] - 1) - z) * spacing[2]
    return float((shape[1] - 1) - y) * spacing[1], float((shape[2] - 1) - z) * spacing[2]


class DoseSum:
    """Suma voxelizada de volúmenes de dosis sobre una rejilla de referencia.

    Cada dosis se remuestrea sobre la rejilla del CT de referencia con la
    matriz 4x4 que lleva su marco de coordenadas al de la referencia (identidad
    si ya está alineada). El resultado acumulado queda en Gy.
    """

    def __init__(self, reference_image):
        self._reference = reference_image
        self._array = np.zeros(reference_image.GetSize()[::-1], dtype=np.float32)
        self._count = 0

    def add(self, dose_volume, matrix=None):
        """Añade una dosis remuestreada con `matrix` (secundaria -> referencia)."""
        matrix = np.eye(4) if matrix is None else matrix
        resampled = rigid_resample(dose_volume.image, matrix, self._reference, 0.0)
        self._array += sitk.GetArrayFromImage(resampled).astype(np.float32)
        self._count += 1
        return self

    @property
    def count(self):
        """Número de dosis acumuladas."""
        return self._count

    @property
    def array(self):
        """Array numpy float32 (nz, ny, nx) con la suma en Gy."""
        return self._array

    @property
    def max_dose(self):
        """Máximo de la suma, en Gy."""
        return float(self._array.max())

    def slice_2d(self, orientation, index):
        """Corte 2D de la suma (Gy), alineado con CTVolume.slice_2d."""
        return _slice_2d_array(self._array, orientation, index)


class DoseArrayView:
    """Envoltorio de un array 3D de dosis (Gy) con la misma API que DoseSum.

    Permite usar resultados en BED/EQD2 en los mismos puntos del código que
    consumen la suma física (slice_2d, max_dose, array).
    """

    def __init__(self, array):
        self._array = np.asarray(array, dtype=np.float32)

    @property
    def array(self):
        return self._array

    @property
    def count(self):
        return 1

    @property
    def max_dose(self):
        return float(self._array.max()) if self._array.size else 0.0

    def slice_2d(self, orientation, index):
        return _slice_2d_array(self._array, orientation, index)


def bed_from_physical(dose_array, n_fractions, alpha_beta):
    """Dosis biológica equivalente (BED) voxel a voxel.

    BED = D * (1 + D / (N * α/β)), con D la dosis total en Gy, N el número de
    fracciones y α/β el array (o escalar) del tejido en Gy.
    """
    d = np.asarray(dose_array, dtype=np.float32)
    ab = np.asarray(alpha_beta, dtype=np.float32)
    n = max(float(n_fractions), 1e-9)
    return d * (1.0 + d / (n * np.maximum(ab, 1e-9)))


def eqd2_from_bed(bed_array, alpha_beta):
    """EQD2 = BED / (1 + 2/α/β), voxel a voxel.

    Donde α/β <= 0 el resultado se deja a 0 (evita división por cero).
    """
    b = np.asarray(bed_array, dtype=np.float32)
    ab = np.asarray(alpha_beta, dtype=np.float32)
    denom = np.where(ab > 0.0, 1.0 + 2.0 / np.maximum(ab, 1e-9), 1.0)
    return np.where(ab > 0.0, b / denom, 0.0)


def build_alpha_beta_matrix(shape, masks, alpha_betas, background_ab=3.0, order=None):
    """Matriz 3D α/β rellenando las estructuras con prioridad de lista.

    `masks` y `alpha_betas` se indexan por estructura; `order` es la lista de
    índices en orden visual (el primero = arriba). El voxel que pertenece a
    varias estructuras lo gana la que está más arriba (se aplica la última).
    """
    ab = np.full(shape, float(background_ab), dtype=np.float32)
    idxs = list(order) if order is not None else list(range(len(masks)))
    for i in reversed(idxs):
        m = masks[i]
        if m is None:
            continue
        m = np.asarray(m, dtype=bool)
        if m.shape == tuple(shape) and m.any():
            ab[m] = float(alpha_betas[i])
    return ab


def build_trf_matrix(shape, masks, trfs, background_trf=1.0, order=None):
    """Matriz 3D de TRF rellenando las estructuras con prioridad de lista.

    Mismo esquema que ``build_alpha_beta_matrix``: la estructura más arriba
    (primera en ``order``) gana el vóxel. Vóxeles sin estructura mantienen
    ``background_trf``.
    """
    trf = np.full(shape, float(background_trf), dtype=np.float32)
    idxs = list(order) if order is not None else list(range(len(masks)))
    for i in reversed(idxs):
        m = masks[i]
        if m is None:
            continue
        m = np.asarray(m, dtype=bool)
        if m.shape == tuple(shape) and m.any():
            trf[m] = float(trfs[i])
    return trf


def _sum_dose_images(images):
    """Suma física (Gy) de las imágenes de un mismo plan en su rejilla nativa.

    Si alguna imagen tiene otra geometría se remuestrea a la de la primera.
    """
    ref = images[0]
    total = sitk.GetArrayFromImage(ref).astype(np.float32).copy()
    for img in images[1:]:
        same_geom = (
            img.GetSize() == ref.GetSize()
            and all(np.isclose(a, b) for a, b in zip(img.GetSpacing(), ref.GetSpacing()))
        )
        if same_geom:
            total += sitk.GetArrayFromImage(img).astype(np.float32)
        else:
            res = sitk.Resample(img, ref, sitk.AffineTransform(3),
                                sitk.sitkLinear, 0.0, img.GetPixelID())
            total += sitk.GetArrayFromImage(res).astype(np.float32)
    return total


def accumulate_physical_dose(plan_groups, reference_image):
    """Suma física (Gy) escalada por prescripción sobre la rejilla de referencia.

    Por cada plan, suma sus imágenes en la rejilla nativa, multiplica por su
    `factor` (prescripción editada / prescripción DICOM) y remuestrea al CT de
    referencia con la matriz del plan. Devuelve un dict con la suma global en
    ``sum`` y la misma suma desglosada por rol en ``by_role``.
    """
    shape = tuple(reference_image.GetSize()[::-1])
    total = np.zeros(shape, dtype=np.float32)
    by_role = {}
    for plan in plan_groups:
        images = plan.get("images") or []
        if not images:
            continue
        role = plan.get("role", "primaria")
        factor = float(plan.get("factor") or 1.0)
        phys = _sum_dose_images(images)
        if factor != 1.0:
            phys = phys * factor
        img = sitk.GetImageFromArray(phys.astype(np.float32))
        img.CopyInformation(images[0])
        matrix = np.asarray(plan.get("matrix", np.eye(4)), dtype=float)
        res = rigid_resample(img, matrix, reference_image, 0.0)
        phys_on_primary = sitk.GetArrayFromImage(res).astype(np.float32)
        total += phys_on_primary
        if role not in by_role:
            by_role[role] = np.zeros(shape, dtype=np.float32)
        by_role[role] += phys_on_primary
    return {"sum": total, "by_role": by_role}


def _eqd2_volume(bed, alpha_beta):
    """EQD2 de un volumen completo, corte a corte para gastar menos memoria."""
    out = np.empty(bed.shape, dtype=np.float32)
    for k in range(bed.shape[0]):
        out[k] = eqd2_from_bed(bed[k], alpha_beta[k])
    return out


def compute_biological_dose(plan_groups, reference_image, masks, alpha_betas, order,
                            background_ab=3.0, trfs=None, background_trf=1.0,
                            trfs_by_role=None, background_trf_by_role=None,
                            progress_cb=None):
    """Acumula dosis biológica equivalente (BED/EQD2) a nivel de vóxel.

    `plan_groups` es una lista de dicts: `matrix` (4x4 del plan hacia el
    primario; identidad para la primaria), `n` (fracciones), `factor`
    (escala de prescripción, 1.0 si no aplica), `role` ("primaria" o
    "secundaria") e `images` (sitk.Image en Gy; varias del mismo plan se
    suman en su rejilla nativa antes de convertir).

    Flujo corregido:
      1. Se construyen las matrices α/β y TRF sobre la rejilla del CT primario
         (sin interpolar nunca).
      2. Para cada plan se remuestrea la **dosis física** (valor continuo,
         interpolación lineal válida) a la rejilla del primario.
      3. La BED se calcula directamente sobre la rejilla primaria usando la
         α/β original sin interpolar.
      4. Si el plan es secundario, la BED se penaliza multiplicando por la
         matriz TRF antes de acumular.
      5. La EQD2 se obtiene de la BED total y de la de cada rol, en todo el
         volumen: no depende de reconocer qué estructura es el cuerpo.

    Devuelve ``{'bed_total', 'eqd2_total', 'bed_by_role', 'eqd2_by_role', 'ab'}``.
    """
    def report(frac, label):
        if progress_cb is not None:
            progress_cb(float(frac), str(label))

    report(2.0, "Construyendo matriz α/β...")
    shape = tuple(reference_image.GetSize()[::-1])
    ab_prim = build_alpha_beta_matrix(shape, masks, alpha_betas, background_ab, order)

    # Matriz TRF de la dosis primaria (no penalizada: TRF unitario). Las dosis
    # de planes previos construyen su propia matriz dentro del bucle, usando la
    # lista de TRF específica de su rol.
    _trfs = trfs if trfs is not None else [1.0] * len(masks)
    if background_trf is None:
        background_trf = 1.0

    def _trf_matrix_for(role):
        if role == "primaria":
            return build_trf_matrix(shape, masks, [1.0] * len(masks), 1.0, order)
        if trfs_by_role is not None and role in trfs_by_role:
            bg = 1.0
            if background_trf_by_role is not None:
                bg = float(background_trf_by_role.get(role, 1.0))
            role_trfs = list(trfs_by_role[role])
            role_trfs = role_trfs + [1.0] * (len(masks) - len(role_trfs))
            return build_trf_matrix(shape, masks, role_trfs, bg, order)
        # Fallback: rol sin datos -> sin penalización.
        return build_trf_matrix(shape, masks, _trfs, background_trf, order)

    report(3.5, "Construyendo matrices TRF...")

    report(5.0, "Convirtiendo planes a BED...")
    n_plans = max(len(plan_groups), 1)
    bed_total = np.zeros(shape, dtype=np.float32)
    bed_by_role = {}
    for k, plan in enumerate(plan_groups):
        base = 5.0 + 85.0 * (k / n_plans)
        step = 85.0 / n_plans
        label = f"Plan {k + 1}/{n_plans}"
        images = plan.get("images") or []
        n = float(plan.get("n") or 0.0)
        matrix = np.asarray(plan.get("matrix", np.eye(4)), dtype=float)
        if not images or n <= 0.0:
            continue
        report(base, f"{label}: sumando dosis del plan...")
        phys = _sum_dose_images(images)
        factor = float(plan.get("factor") or 1.0)
        if factor != 1.0:
            phys = phys * factor
        report(base + 0.3 * step, f"{label}: remuestreando dosis al CT primario...")
        phys_img = sitk.GetImageFromArray(phys.astype(np.float32))
        phys_img.CopyInformation(images[0])
        phys_reg = rigid_resample(phys_img, matrix, reference_image, 0.0)
        phys_on_primary = sitk.GetArrayFromImage(phys_reg).astype(np.float32)
        report(base + 0.55 * step, f"{label}: calculando BED (α/β sin interpolar)...")
        bed_plan = bed_from_physical(phys_on_primary, n, ab_prim)
        role = plan.get("role", "primaria")
        if role != "primaria":
            bed_plan = bed_plan * _trf_matrix_for(role)
        bed_total += bed_plan
        if role not in bed_by_role:
            bed_by_role[role] = np.zeros(shape, dtype=np.float32)
        bed_by_role[role] += bed_plan

    report(90.0, "Convirtiendo a EQD2...")
    eqd2 = _eqd2_volume(bed_total, ab_prim)
    eqd2_by_role = {
        role: _eqd2_volume(bed_arr, ab_prim) for role, bed_arr in bed_by_role.items()
    }
    report(100.0, "Listo.")
    return {
        "bed_total": bed_total,
        "eqd2_total": eqd2,
        "bed_by_role": bed_by_role,
        "eqd2_by_role": eqd2_by_role,
        "ab": ab_prim,
    }


def biological_parameters(plan_groups, alpha_betas, background_ab, trfs_by_role,
                          background_trf_by_role, order):
    """Todo lo que cambia la BED/EQD2, en un dict que se puede comparar.

    El TRF del plan primario no entra porque está fijado a 1.
    """
    def number(v):
        return round(float(v), 4)

    return {
        "plans": [
            (str(g.get("uid", "")), g.get("role", "primaria"),
             int(g.get("n") or 0), number(g.get("factor") or 1.0))
            for g in plan_groups if g.get("images")
        ],
        "alpha_betas": [number(v) for v in alpha_betas],
        "background_ab": number(background_ab),
        "trfs": {role: [number(v) for v in values]
                 for role, values in trfs_by_role.items() if role != "primaria"},
        "background_trfs": {role: number(v)
                            for role, v in background_trf_by_role.items()
                            if role != "primaria"},
        "order": [int(i) for i in order],
    }


def biological_changes(old, new, names):
    """Lista legible de lo que ha cambiado entre dos `biological_parameters`.

    `names` son los nombres de las estructuras. Lista vacía si nada cambia la
    BED/EQD2.
    """
    changes = []

    def name(i):
        return names[i] if i < len(names) else f"estructura {i + 1}"

    def compare(label, a, b, unit=""):
        if a != b:
            changes.append(f"{label} ({a:g} → {b:g}{unit})")

    for i, (a, b) in enumerate(zip(old["alpha_betas"], new["alpha_betas"])):
        compare(f"α/β de {name(i)}", a, b, " Gy")
    compare("α/β de fondo", old["background_ab"], new["background_ab"], " Gy")
    for role, values in new["trfs"].items():
        before = old["trfs"].get(role, [1.0] * len(values))
        for i, (a, b) in enumerate(zip(before, values)):
            compare(f"TRF de {name(i)} en {role}", a, b)
    for role, b in new["background_trfs"].items():
        compare(f"TRF de fondo en {role}", old["background_trfs"].get(role, 1.0), b)
    for (_, role, n_a, f_a), (_, _, n_b, f_b) in zip(old["plans"], new["plans"]):
        compare(f"fracciones del {plan_label(role).lower()}"
                if role == "primaria" else f"fracciones de {role}", n_a, n_b)
        compare(f"escala de dosis de {role_label(role)}", f_a, f_b)
    if old["order"] != new["order"]:
        changes.append("orden de prioridad de las estructuras")
    if not changes and old != new:
        changes.append("datos de los planes o de las estructuras")
    return changes


def dose_scope(view, plans):
    """Qué dosis se está evaluando: (texto, ¿es toda la acumulada?, detalle).

    `view` es "sum" o el rol de un plan suelto. `plans` es una lista de (rol,
    ¿entra?) con cada plan cargado, en el orden en que se quieren nombrar: en
    BED y EQD2 no entran los que no tienen número de fracciones.
    """
    def text(role):
        return "plan primario" if role == "primaria" else str(role)

    def the(role):
        return "el plan primario" if role == "primaria" else str(role)

    counted = {}        # rol -> [¿entra?, ...] de sus planes
    for role, enters in plans:
        counted.setdefault(role, []).append(bool(enters))
    inside = [r for r, flags in counted.items() if any(flags)]
    left_out = [the(r) if not any(flags) else f"parte de {the(r)}".replace("de el", "del")
                for r, flags in counted.items() if not all(flags)]
    note = f"No incluye {', '.join(left_out)} (sin número de fracciones)." if left_out else ""
    if view in (None, "sum"):
        names = " + ".join(text(r) for r in inside)
        if left_out:
            return f"Suma incompleta ({names or 'ningún plan'})", False, note
        if len(inside) == 1:
            return f"Suma total (solo hay {names})", True, ""
        return f"Suma total ({names})", True, ""
    others = [the(r) for r in counted if r != view]
    if not others and not left_out:
        return f"{text(view)[0].upper()}{text(view)[1:]} (único plan cargado)", True, ""
    detail = f"No es la dosis acumulada: falta {', '.join(others)}." if others else ""
    if not all(counted.get(view, [True])):
        detail = f"{detail} A este plan le faltan dosis sin número de fracciones.".strip()
    return f"Solo {text(view)}", False, detail


def _jet_colormap(n=256):
    """Tabla de colores 'jet' (azul -> cian -> verde -> amarillo -> rojo)."""
    x = np.arange(n) / max(n - 1, 1)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=1)


_JET = _jet_colormap()


def render_dose_overlay(dose_slice, vmin_gy, vmax_gy, opacity=0.6):
    """Compone el colorwash RGBA de la dosis para un corte.

    La dosis (Gy) se mapea a la colormap jet en el rango [vmin_gy, vmax_gy].
    Valores por debajo de vmin_gy se vuelven transparentes (alpha=0).
    Devuelve (H, W, 4) uint8 o None si no hay dosis que pintar.
    """
    if dose_slice is None:
        return None
    d = np.asarray(dose_slice, dtype=np.float32)
    vmin = float(vmin_gy)
    vmax = float(vmax_gy)
    if vmax <= vmin:
        vmax = vmin + 1.0
    t = np.clip((d - vmin) / (vmax - vmin), 0.0, 1.0)
    idx = (t * 255.0).astype(np.uint8)
    rgb = _JET[idx]  # (H, W, 3) en 0-1
    alpha = (t * 255.0 * float(np.clip(opacity, 0.0, 1.0))).astype(np.uint8)
    out = np.empty(d.shape + (4,), dtype=np.uint8)
    out[..., :3] = (rgb * 255.0).astype(np.uint8)
    out[..., 3] = alpha
    return out


def jet_color(t):
    """Color RGB (0-255) de la colormap jet para una fracción t en [0, 1]."""
    t = float(np.clip(t, 0.0, 1.0))
    idx = int(round(t * 255.0))
    return [int(c * 255.0) for c in _JET[idx]]


def compute_dvh(dose_array, mask, num_bins=400):
    """Histograma dosis-volumen acumulativo de una estructura.

    Devuelve (x_gy, y_pct): dosis en Gy (centros de bin) y porcentaje del
    volumen de la estructura que recibe al menos esa dosis. Si la máscara está
    vacía devuelve arrays con un solo elemento.
    """
    vals = np.asarray(dose_array, dtype=np.float32)[np.asarray(mask, dtype=bool)]
    return _dvh_from_values(vals, num_bins)


def _dvh_from_values(vals, num_bins=400):
    """DVH acumulativo (x_gy, y_pct) a partir de las dosis de los vóxeles."""
    vals = np.asarray(vals, dtype=np.float32)
    if vals.size == 0:
        return np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32)
    dmax = float(vals.max())
    if dmax <= 0.0:
        return np.array([0.0], dtype=np.float32), np.array([100.0], dtype=np.float32)
    bins = np.linspace(0.0, dmax, num_bins + 1)
    counts, edges = np.histogram(vals, bins=bins)
    pct = np.cumsum(counts[::-1])[::-1] / vals.size * 100.0
    x = (edges[:-1] + edges[1:]) / 2.0
    # Se añade el punto (dmax, 0 %): el 100% acumulado de la curva termina en la
    # dosis máxima real de la estructura (el último centro de bin lo subestima).
    x = np.append(x, dmax)
    pct = np.append(pct, 0.0)
    return x.astype(np.float32), pct.astype(np.float32)


# ---------------------------------------------------------------------------
# DVH: lectura de curvas (interpolación) y restricciones clínicas.
# ---------------------------------------------------------------------------

def dvh_Vd(x_gy, y_pct, dose_gy):
    """Volumen (%) que recibe al menos `dose_gy` Gy, interpolando la curva.

    `x_gy` es creciente, `y_pct` no creciente (curva DVH acumulada). Clampa a
    0 % por encima de la dosis máxima y a 100 % por debajo de la mínima.
    """
    x = np.asarray(x_gy, dtype=np.float32)
    y = np.asarray(y_pct, dtype=np.float32)
    if x.size < 2 or y.size < 2:
        return 0.0
    dose = float(dose_gy)
    if dose <= x[0]:
        return 100.0
    if dose >= x[-1]:
        return 0.0
    return float(np.interp(dose, x, y))


def dvh_Dv(x_gy, y_pct, volume_pct):
    """Dosis (Gy) que recibe `volume_pct` % del volumen, por interpolación inversa.

    Como la curva DVH es monótona no creciente, se invierte (y_creciente, x_gy)
    y se interpola la dosis para la que el volumen acumulado es `volume_pct`.
    Clampa: 100 % -> 0 Gy; por debajo del volumen mínimo acumulado -> dosis máxima.
    """
    x = np.asarray(x_gy, dtype=np.float32)
    y = np.asarray(y_pct, dtype=np.float32)
    if x.size < 2 or y.size < 2:
        return 0.0
    vol = float(volume_pct)
    if vol <= 0.0:
        return float(x[-1])
    if vol >= 100.0:
        return 0.0
    # y[::-1] es no decreciente -> válido para np.interp.
    return float(np.interp(vol, y[::-1], x[::-1]))


def structure_volume_cc(mask, spacing_mm):
    """Volumen (cc) de una máscara 3D dados los espaciados de vóxel en mm.

    `mask` es bool 3D (nz, ny, nx) y `spacing_mm` una tupla (sx, sy, sz) en mm
    (el volumen es el producto de los tres, independiente del orden).
    """
    count = int(np.asarray(mask, dtype=bool).sum())
    sp = np.asarray(spacing_mm, dtype=np.float64)
    if sp.size == 0:
        return 0.0
    voxel_mm3 = float(np.prod(sp))
    return count * voxel_mm3 / 1000.0


class ConstraintResult:
    """Resultado de evaluar una restricción sobre una curva DVH."""

    __slots__ = ("actual", "limit", "passed", "warning", "summary", "unit", "op")

    def __init__(self, actual, limit, passed, summary, unit="", op="≤", warning=False):
        self.actual = float(actual)
        self.limit = float(limit)
        self.passed = bool(passed)
        self.warning = bool(warning)
        self.summary = str(summary)
        self.unit = unit
        self.op = op

    def formatted(self, decimals=2):
        """Texto legible del resultado (real vs. límite, con unidades)."""
        if self.unit:
            return (
                f"real: {self.actual:.{decimals}f} {self.unit} "
                f"{self.op} límite: {self.limit:.{decimals}f} {self.unit}"
            )
        return self.summary


class StructureDVH:
    """Datos DVH de una estructura: curva acumulativa + estadísticos + volumen.

    `x` son dosis (Gy) y `y` el porcentaje de volumen que recibe ≥ x. Además
    `dmin`/`dmax`/`dmean` son valores exactos de voxel (Gy) y `volume_cc` el
    volumen de la estructura en centímetros cúbicos.
    """

    __slots__ = ("x", "y", "dmin", "dmax", "dmean", "volume_cc")

    def __init__(self, x, y, dmin, dmax, dmean, volume_cc):
        self.x = x
        self.y = y
        self.dmin = float(dmin)
        self.dmax = float(dmax)
        self.dmean = float(dmean)
        self.volume_cc = float(volume_cc)


def build_structure_dvh(dose_array, mask, spacing_mm):
    """Construye un `StructureDVH` para una estructura dada una matriz de dosis.

    `dose_array` es la matriz 3D de dosis en Gy, `mask` la máscara booleana de
    la estructura y `spacing_mm` el espaciado de vóxel (mm). Devuelve curva
    DVH y estadísticos exactos sobre los vóxeles de la estructura.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    vals = np.asarray(dose_array, dtype=np.float32)[mask_bool]
    volume_cc = structure_volume_cc(mask_bool, spacing_mm)
    return structure_dvh_from_values(vals, volume_cc)


def structure_dvh_from_values(vals, volume_cc):
    """`StructureDVH` a partir de las dosis (Gy) de los vóxeles de la estructura.

    Es el mismo cálculo que `build_structure_dvh`, pero sin la matriz 3D: lo
    usa la incertidumbre de registro, que solo evalúa los vóxeles del órgano.
    """
    vals = np.asarray(vals, dtype=np.float32)
    x, y = _dvh_from_values(vals)
    if vals.size:
        dmin = float(vals.min())
        dmax = float(vals.max())
        dmean = float(vals.mean())
    else:
        dmin = dmax = dmean = 0.0
    return StructureDVH(x, y, dmin, dmax, dmean, volume_cc)


class DVHConstraint:
    """Restricción clínica evaluable sobre un `StructureDVH`.

    Base extensible: las métricas se añaden como subclases implementando
    `evaluate` sin tocar la interpolación. `op` ('max'/'min') define si el
    límite es un máximo (≤) o un mínimo (≥).
    """

    def __init__(self, structure_index=None, op="max", tolerance=0.0):
        self.structure_index = structure_index
        self.op = op if op in ("max", "min") else "max"
        self.tolerance = float(tolerance)

    @property
    def op_symbol(self):
        return "≤" if self.op == "max" else "≥"

    @property
    def description(self):
        raise NotImplementedError

    def _evaluate_status(self, actual, limit):
        """Devuelve (passed, warning) comparando el valor real con el límite.
        Dentro de la tolerancia se considera aviso; fuera de ella, fallo."""
        if self.op == "max":
            if actual <= limit:
                return True, False
            if actual <= limit + self.tolerance:
                return False, True
            return False, False
        else:
            if actual >= limit:
                return True, False
            if actual >= limit - self.tolerance:
                return False, True
            return False, False

    def evaluate(self, dvh):
        raise NotImplementedError


class VAtDoseConstraint(DVHConstraint):
    """V_Dosis: el volumen que recibe ≥ `dose_gy` Gy, con límite en % o cc.

    Con `unit='cc'` el volumen real se obtiene de `dvh.volume_cc`.
    """

    def __init__(self, dose_gy, limit_volume, unit="pct", op="max", structure_index=None, tolerance=0.0):
        super().__init__(structure_index, op, tolerance)
        self.dose_gy = float(dose_gy)
        self.limit_volume = float(limit_volume)
        self.unit = unit if unit in ("pct", "cc") else "pct"

    @property
    def label_unit(self):
        return "cc" if self.unit == "cc" else "%"

    @property
    def description(self):
        return f"V_{self.dose_gy:g} Gy {self.op_symbol} {self.limit_volume:g} {self.label_unit}"

    def evaluate(self, dvh):
        pct = dvh_Vd(dvh.x, dvh.y, self.dose_gy)
        if self.unit == "cc":
            if dvh.volume_cc <= 0.0:
                return ConstraintResult(
                    0.0, self.limit_volume, False,
                    f"{self.description} (volumen de la estructura desconocido)",
                )
            actual = pct / 100.0 * dvh.volume_cc
            unit = "cc"
        else:
            actual = pct
            unit = "%"
        passed, warning = self._evaluate_status(actual, self.limit_volume)
        return ConstraintResult(
            actual, self.limit_volume, passed,
            self.description, unit=unit, op=self.op_symbol, warning=warning,
        )


class DAtVolumeConstraint(DVHConstraint):
    """D_Volumen: la dosis que recibe `volume_value` (en % o cc) del volumen.

    Con `unit='cc'` se convierte a % del volumen total usando `dvh.volume_cc`.
    """

    def __init__(self, volume_value, unit, limit_gy, op="max", structure_index=None, tolerance=0.0):
        super().__init__(structure_index, op, tolerance)
        self.volume_value = float(volume_value)
        self.unit = unit if unit in ("pct", "cc") else "pct"
        self.limit_gy = float(limit_gy)

    @property
    def label_volume(self):
        return "cc" if self.unit == "cc" else "%"

    @property
    def description(self):
        return f"D_{self.volume_value:g} {self.label_volume} {self.op_symbol} {self.limit_gy:g} Gy"

    def evaluate(self, dvh):
        if self.unit == "cc":
            if dvh.volume_cc <= 0.0:
                return ConstraintResult(
                    0.0, self.limit_gy, False,
                    f"{self.description} (volumen de la estructura desconocido)",
                )
            volume_pct = self.volume_value / dvh.volume_cc * 100.0
        else:
            volume_pct = self.volume_value
        actual = dvh_Dv(dvh.x, dvh.y, volume_pct)
        passed, warning = self._evaluate_status(actual, self.limit_gy)
        return ConstraintResult(
            actual, self.limit_gy, passed,
            self.description, unit="Gy", op=self.op_symbol, warning=warning,
        )


class DMaxConstraint(DVHConstraint):
    """D_max: la dosis máxima recibida por la estructura, con límite ≤/≥."""

    def __init__(self, limit_gy, op="max", structure_index=None, tolerance=0.0):
        super().__init__(structure_index, op, tolerance)
        self.limit_gy = float(limit_gy)

    @property
    def description(self):
        return f"D_max {self.op_symbol} {self.limit_gy:g} Gy"

    def evaluate(self, dvh):
        passed, warning = self._evaluate_status(dvh.dmax, self.limit_gy)
        return ConstraintResult(
            dvh.dmax, self.limit_gy, passed,
            self.description, unit="Gy", op=self.op_symbol, warning=warning,
        )


class DMeanConstraint(DVHConstraint):
    """D_mean: la dosis media recibida por la estructura, con límite ≤/≥."""

    def __init__(self, limit_gy, op="max", structure_index=None, tolerance=0.0):
        super().__init__(structure_index, op, tolerance)
        self.limit_gy = float(limit_gy)

    @property
    def description(self):
        return f"D_mean {self.op_symbol} {self.limit_gy:g} Gy"

    def evaluate(self, dvh):
        passed, warning = self._evaluate_status(dvh.dmean, self.limit_gy)
        return ConstraintResult(
            dvh.dmean, self.limit_gy, passed,
            self.description, unit="Gy", op=self.op_symbol, warning=warning,
        )


class DMinConstraint(DVHConstraint):
    """D_min: la dosis mínima recibida por la estructura, con límite ≤/≥."""

    def __init__(self, limit_gy, op="max", structure_index=None, tolerance=0.0):
        super().__init__(structure_index, op, tolerance)
        self.limit_gy = float(limit_gy)

    @property
    def description(self):
        return f"D_min {self.op_symbol} {self.limit_gy:g} Gy"

    def evaluate(self, dvh):
        passed, warning = self._evaluate_status(dvh.dmin, self.limit_gy)
        return ConstraintResult(
            dvh.dmin, self.limit_gy, passed,
            self.description, unit="Gy", op=self.op_symbol, warning=warning,
        )


def _contour_lines_at_level(array, level):
    """Líneas de contorno (marching squares) para un nivel de dosis.

    Devuelve una lista de arrays (n, 2) con coordenadas (fila, columna). Usa
    scikit-image si está disponible; si no, aproxima el contorno por píxeles
    frontera del umbral.
    """
    try:
        from skimage.measure import find_contours

        return find_contours(np.asarray(array, dtype=np.float32), float(level))
    except Exception:  # noqa: BLE001 - fallback sin scikit-image
        mask = np.asarray(array, dtype=np.float32) >= float(level)
        ys, xs = np.where(mask)
        return [np.column_stack([ys, xs])] if ys.size else []


def render_isodose_overlay(dose_slice, levels_gy, colors=None, opacity=1.0):
    """Dibuja líneas de isodosis sobre un corte de dosis.

    `levels_gy` son los niveles en Gy y `colors` opcionalmente sus colores RGB
    (lista de [r, g, b]); si es None se colorean con la colormap jet según la
    fracción de nivel. Devuelve un overlay RGBA (H, W, 4) uint8 o None si no
    hay nada que dibujar.
    """
    d = np.asarray(dose_slice, dtype=np.float32)
    if levels_gy is None or not len(list(levels_gy)):
        return None
    h, w = d.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    levels = list(levels_gy)
    max_level = max(float(x) for x in levels)
    has_colors = colors is not None and len(colors) >= len(levels)
    for i, level in enumerate(levels):
        color = colors[i] if has_colors else jet_color(
            float(level) / max_level if max_level > 0 else 1.0
        )
        lines = _contour_lines_at_level(d, level)
        if not lines:
            continue
        painted = False
        try:
            from PIL import Image, ImageDraw

            mask_img = Image.new("1", (w, h), 0)
            draw = ImageDraw.Draw(mask_img)
            for line in lines:
                pts = [(float(c), float(r)) for r, c in line]
                if len(pts) >= 2:
                    draw.line(pts, fill=1, width=1)
            px = np.asarray(mask_img, dtype=bool)
            if px.any():
                overlay[px] = [
                    int(color[0]), int(color[1]), int(color[2]),
                    int(255.0 * float(np.clip(opacity, 0.0, 1.0))),
                ]
                painted = True
        except Exception:  # noqa: BLE001 - fallback sin PIL: píxeles del contorno
            for line in lines:
                for r, c in line:
                    rr, cc = int(round(r)), int(round(c))
                    if 0 <= rr < h and 0 <= cc < w:
                        overlay[rr, cc] = [
                            int(color[0]), int(color[1]), int(color[2]),
                            int(255.0 * float(np.clip(opacity, 0.0, 1.0))),
                        ]
                        painted = True
        if not painted:
            continue
    return overlay if overlay[..., 3].any() else None


# ---------------------------------------------------------------------------
# Incertidumbre del registro rígido (peor caso dentro de una esfera).
#
# El registro de cada CT previo (matriz del SRO) puede estar desplazado. Para
# un error de traslación t (mm, en el sistema del CT primario) la matriz real
# sería T(t)·M, es decir, la dosis del plan previo queda desplazada +t sobre
# el primario. Las estructuras y la dosis primaria no se mueven.
#
# Para cada restricción se busca, dentro de la esfera |t| ≤ radio, el
# desplazamiento que más empeora su valor (≤: el que más lo sube; ≥: el que
# más lo baja). También se busca el mejor caso, para dar el resultado como
# intervalo. Para ir rápido solo se remuestrea la caja que encierra cada
# estructura, con la misma interpolación lineal que el resto del programa.
# ---------------------------------------------------------------------------

UNCERTAINTY_MODES = ("physical", "bed", "eqd2")

# Vecinos de un punto en una rejilla cúbica (26 direcciones).
_NEIGHBOURS_26 = np.array(
    [(dx, dy, dz)
     for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
     if (dx, dy, dz) != (0, 0, 0)],
    dtype=float,
)


def _crop_reference(reference_image, mask):
    """Rejilla (solo geometría) del primario recortada a la caja de `mask`.

    Devuelve (imagen sitk de la caja, máscara local recortada). Remuestrear
    solo esta caja es mucho más rápido que el volumen completo y da los mismos
    valores en los vóxeles de la estructura.
    """
    zz, yy, xx = np.nonzero(mask)
    lo = (int(xx.min()), int(yy.min()), int(zz.min()))
    hi = (int(xx.max()) + 1, int(yy.max()) + 1, int(zz.max()) + 1)
    size = [h - l for l, h in zip(lo, hi)]
    crop = sitk.Image(size, sitk.sitkUInt8)
    crop.SetSpacing(reference_image.GetSpacing())
    crop.SetDirection(reference_image.GetDirection())
    crop.SetOrigin(reference_image.TransformIndexToPhysicalPoint(lo))
    local = np.asarray(mask, dtype=bool)[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    return crop, local


class _PlanSampler:
    """Dosis física de un plan (Gy, rejilla nativa) remuestreable con error.

    Con un error de registro t la matriz plan -> primario pasa a ser T(t)·M:
    la dosis del plan queda desplazada +t sobre el CT primario. Se usa la
    misma interpolación que el resto del programa (`rigid_resample`).
    """

    def __init__(self, plan):
        images = plan["images"]
        phys = _sum_dose_images(images)
        factor = float(plan.get("factor") or 1.0)
        if factor != 1.0:
            phys = phys * factor
        self.image = sitk.GetImageFromArray(phys.astype(np.float32))
        self.image.CopyInformation(images[0])
        self.role = plan.get("role", "primaria")
        self.n = float(plan.get("n") or 0.0)
        self.matrix = np.asarray(plan.get("matrix", np.eye(4)), dtype=float)

    def sample(self, crop, local_mask, shift_mm):
        """Dosis (Gy) en los vóxeles de `local_mask` con el error `shift_mm`."""
        matrix = self.matrix
        if np.any(shift_mm):
            translation = np.eye(4)
            translation[:3, 3] = np.asarray(shift_mm, dtype=float)
            matrix = translation @ matrix
        resampled = rigid_resample(self.image, matrix, crop, 0.0)
        return sitk.GetArrayViewFromImage(resampled)[local_mask].astype(np.float32)


class _StructureEvaluator:
    """Dosis de una estructura (modo físico/BED/EQD2) para un juego de errores.

    La contribución de la dosis primaria se calcula una sola vez; las de los
    planes previos se recalculan para cada desplazamiento de su rol. Los DVH
    se guardan en caché por desplazamiento (varias restricciones de la misma
    estructura comparten las evaluaciones).
    """

    def __init__(self, mask, reference_image, samplers, mode, spacing_mm,
                 ab_values=None, trf_values_by_role=None):
        mask = np.asarray(mask, dtype=bool)
        self._crop, self._local = _crop_reference(reference_image, mask)
        self._mode = mode
        self._ab = ab_values
        self._trf = trf_values_by_role or {}
        self.volume_cc = structure_volume_cc(mask, spacing_mm)
        self.voxel_count = int(self._local.sum())
        self._fixed = np.zeros(self.voxel_count, dtype=np.float32)
        self._moving = []
        zero = np.zeros(3)
        for sampler in samplers:
            if mode != "physical" and sampler.n <= 0.0:
                continue  # mismo criterio que compute_biological_dose
            if sampler.role == "primaria":
                phys = sampler.sample(self._crop, self._local, zero)
                self._fixed += self._contribution(sampler, phys)
            else:
                self._moving.append(sampler)
        self._cache = {}
        self.evaluations = 0

    def _contribution(self, sampler, phys):
        if self._mode == "physical":
            return phys
        bed = bed_from_physical(phys, sampler.n, self._ab)
        if sampler.role != "primaria":
            trf = self._trf.get(sampler.role)
            if trf is not None:
                bed = bed * trf
        return bed

    def dvh(self, shifts):
        """`StructureDVH` con los errores `shifts` ({rol: (x, y, z) mm})."""
        key = tuple(sorted(
            (role, tuple(np.round(np.asarray(t, dtype=float), 4)))
            for role, t in shifts.items()
        ))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        total = self._fixed.copy()
        zero = np.zeros(3)
        for sampler in self._moving:
            shift = shifts.get(sampler.role, zero)
            phys = sampler.sample(self._crop, self._local, shift)
            total += self._contribution(sampler, phys)
        if self._mode == "eqd2":
            total = eqd2_from_bed(total, self._ab)
        dvh = structure_dvh_from_values(total, self.volume_cc)
        self._cache[key] = dvh
        self.evaluations += 1
        return dvh


def _sphere_grid(radius, step):
    """Puntos de una rejilla cúbica de paso `step` dentro de la esfera, más
    las 26 direcciones de la rejilla llevadas a la superficie."""
    n = int(np.floor(radius / step + 1e-9))
    axis = step * np.arange(-n, n + 1, dtype=float)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    grid = grid[np.linalg.norm(grid, axis=1) <= radius + 1e-6]
    surface = _NEIGHBOURS_26 / np.linalg.norm(_NEIGHBOURS_26, axis=1)[:, None] * radius
    points = np.concatenate([np.zeros((1, 3)), grid, surface])
    _, keep = np.unique(np.round(points, 6), axis=0, return_index=True)
    return points[np.sort(keep)]


def _project_to_sphere(points, radius):
    """Lleva a la superficie de la esfera los puntos que quedan fuera."""
    norms = np.linalg.norm(points, axis=1)
    scale = np.minimum(1.0, radius / np.maximum(norms, 1e-12))
    return points * scale[:, None]


def _constraint_score(constraint, dvh):
    """(puntuación, resultado): cuanto mayor la puntuación, peor el caso.

    Para límites máximos (≤) empeora al subir el valor; para mínimos (≥) al
    bajar. Devuelve puntuación None si la restricción no se puede evaluar.
    """
    result = constraint.evaluate(dvh)
    if not result.unit:
        return None, result
    score = result.actual if constraint.op == "max" else -result.actual
    return float(score), result


def _search_role_extreme(score_fn, shifts, role, radius):
    """Busca el error de `role` que maximiza `score_fn` con los demás fijos.

    Rejilla gruesa (paso radio/2 más la superficie) y después ascenso por
    vecinos con pasos radio/5 y radio/10, siempre dentro de la esfera.
    """
    best_t = np.asarray(shifts[role], dtype=float)
    best = score_fn(shifts)
    tol = 1e-6

    def score_at(t):
        trial = dict(shifts)
        trial[role] = t
        return score_fn(trial)

    for t in _sphere_grid(radius, radius / 2.0):
        s = score_at(t)
        if s > best + tol * max(1.0, abs(best)):
            best, best_t = s, t
    for step in (radius / 5.0, radius / 10.0):
        for _ in range(50):
            candidates = _project_to_sphere(best_t + step * _NEIGHBOURS_26, radius)
            improved = False
            for t in candidates:
                s = score_at(t)
                if s > best + tol * max(1.0, abs(best)):
                    best, best_t, improved = s, t, True
            if not improved:
                break
    return best_t, best


def _search_extreme(score_fn, roles, radius):
    """Errores {rol: (x, y, z)} que maximizan `score_fn` dentro de la esfera.

    Con un solo plan previo es una búsqueda directa; con varios se alterna la
    búsqueda de cada rol (con los demás fijos) hasta que nada cambia.
    """
    shifts = {role: np.zeros(3) for role in roles}
    best = score_fn(shifts)
    for _ in range(3 if len(roles) > 1 else 1):
        changed = False
        for role in roles:
            t, s = _search_role_extreme(score_fn, shifts, role, radius)
            if not np.allclose(t, shifts[role]):
                changed = True
            shifts[role] = t
            best = s
        if not changed:
            break
    return shifts, best


def _role_trf_matrix(masks, role, trfs_by_role, background_trf_by_role, order, shape):
    """Matriz TRF de un rol previo (misma prioridad que `compute_biological_dose`).

    Devuelve None si el rol no tiene TRF (equivale a no penalizar).
    """
    if not trfs_by_role or role not in trfs_by_role:
        return None
    role_trfs = list(trfs_by_role[role])
    role_trfs = role_trfs + [1.0] * (len(masks) - len(role_trfs))
    bg = 1.0
    if background_trf_by_role is not None:
        bg = float(background_trf_by_role.get(role, 1.0))
    return build_trf_matrix(shape, masks, role_trfs, bg, order)


def registration_uncertainty(plan_groups, reference_image, masks, constraints,
                             mode="physical", radius_mm=5.0, alpha_betas=None,
                             order=None, background_ab=3.0, trfs_by_role=None,
                             background_trf_by_role=None, progress_cb=None):
    """Peor caso de cada restricción con un error de registro de hasta `radius_mm`.

    `plan_groups` tiene el mismo formato que en `compute_biological_dose`. Los
    planes de rol "primaria" no se desplazan; cada rol previo (un CT previo con
    su propia matriz) recibe su propio error de traslación. Con varios previos
    se busca el peor caso combinado alternando la búsqueda de cada uno.

    `constraints` es una lista de (índice de estructura, DVHConstraint) y
    `mode` uno de "physical", "bed" o "eqd2" (la dosis total en ese modo).

    Además del peor caso se busca el mejor (el error más favorable), para dar
    el resultado como intervalo.

    Devuelve una lista (mismo orden) de dicts con ``nominal``, ``worst`` y
    ``best`` (ConstraintResult), ``delta`` y ``best_delta`` (diferencia con el
    nominal), ``shifts`` y ``best_shifts`` ({rol: array (x, y, z) en mm,
    coordenadas DICOM del paciente}), ``low``/``high`` (extremos del
    intervalo) y ``evaluations``; o un dict con ``error`` si no se pudo
    evaluar.
    """
    def report(frac, label):
        if progress_cb is not None:
            progress_cb(float(frac), str(label))

    if mode not in UNCERTAINTY_MODES:
        raise ValueError(f"Modo de dosis desconocido: {mode}")
    radius = float(radius_mm)
    if radius <= 0.0:
        raise ValueError("El radio de incertidumbre debe ser mayor que 0 mm.")
    plans = [p for p in plan_groups if p.get("images")]
    roles = []
    for plan in plans:
        role = plan.get("role", "primaria")
        if role != "primaria" and role not in roles:
            roles.append(role)
    if not roles:
        raise ValueError(
            "No hay dosis de planes previos registrados: el error de registro "
            "solo afecta a las dosis que se mueven con la matriz del SRO."
        )

    report(1.0, "Preparando dosis de los planes...")
    samplers = [_PlanSampler(p) for p in plans]
    shape = tuple(reference_image.GetSize()[::-1])
    spacing = reference_image.GetSpacing()

    ab_full = None
    trf_full_by_role = {}
    if mode != "physical":
        abs_list = list(alpha_betas or [])
        abs_list = abs_list + [3.0] * (len(masks) - len(abs_list))
        ab_full = build_alpha_beta_matrix(shape, masks, abs_list, background_ab, order)
        trf_full_by_role = {
            role: _role_trf_matrix(masks, role, trfs_by_role,
                                   background_trf_by_role, order, shape)
            for role in roles
        }

    evaluators = {}
    results = []
    n_total = max(len(constraints), 1)
    for k, (struct_idx, constraint) in enumerate(constraints):
        label = f"Restricción {k + 1}/{n_total}"
        report(2.0 + 96.0 * k / n_total, f"{label}: buscando el peor caso...")
        if struct_idx is None or not (0 <= struct_idx < len(masks)):
            results.append({"error": "Estructura no encontrada"})
            continue
        evaluator = evaluators.get(struct_idx)
        if evaluator is None:
            mask = np.asarray(masks[struct_idx], dtype=bool)
            if mask.shape != shape or not mask.any():
                results.append({"error": "Estructura vacía o fuera de la rejilla"})
                continue
            ab_values = ab_full[mask] if ab_full is not None else None
            trf_values = {
                role: (trf[mask] if trf is not None else None)
                for role, trf in trf_full_by_role.items()
            }
            evaluator = _StructureEvaluator(
                mask, reference_image, samplers, mode, spacing,
                ab_values=ab_values, trf_values_by_role=trf_values,
            )
            evaluators[struct_idx] = evaluator

        zero_shifts = {role: np.zeros(3) for role in roles}
        nominal_score, nominal = _constraint_score(constraint, evaluator.dvh(zero_shifts))
        if nominal_score is None:
            results.append({"error": nominal.summary, "nominal": nominal})
            continue

        def score_fn(shifts, sign=1.0, constraint=constraint, evaluator=evaluator):
            score, _ = _constraint_score(constraint, evaluator.dvh(shifts))
            return float("-inf") if score is None else sign * score

        report(2.0 + 96.0 * (k + 0.5) / n_total, f"{label}: buscando el mejor caso...")
        worst_shifts, _ = _search_extreme(score_fn, roles, radius)
        best_shifts, _ = _search_extreme(
            lambda s, f=score_fn: f(s, sign=-1.0), roles, radius
        )
        _, worst = _constraint_score(constraint, evaluator.dvh(worst_shifts))
        _, best = _constraint_score(constraint, evaluator.dvh(best_shifts))
        results.append({
            "nominal": nominal,
            "worst": worst,
            "best": best,
            "delta": worst.actual - nominal.actual,
            "best_delta": best.actual - nominal.actual,
            "low": min(worst.actual, best.actual, nominal.actual),
            "high": max(worst.actual, best.actual, nominal.actual),
            "shifts": {r: np.asarray(t, dtype=float) for r, t in worst_shifts.items()},
            "best_shifts": {r: np.asarray(t, dtype=float) for r, t in best_shifts.items()},
            "evaluations": evaluator.evaluations,
        })
    report(100.0, "Listo.")
    return results
