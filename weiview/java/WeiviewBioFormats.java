// 本地元数据桥：只读取，不启动 GUI、不运行升级检查、不写入源目录。
import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.databind.ObjectMapper;
import loci.common.DebugTools;
import loci.formats.FormatTools;
import loci.formats.ImageReader;
import loci.formats.MetadataTools;
import loci.formats.meta.IMetadata;
import ome.units.UNITS;
import ome.units.quantity.Length;

public final class WeiviewBioFormats {
    private static Double micrometers(Length length) {
        if (length == null || !length.unit().isConvertible(UNITS.MICROMETER)) return null;
        double value = length.value(UNITS.MICROMETER).doubleValue();
        return Double.isFinite(value) && value > 0 ? value : null;
    }

    private static String dtype(int type) {
        switch (type) {
            case FormatTools.INT8: return "int8";
            case FormatTools.UINT8: return "uint8";
            case FormatTools.INT16: return "int16";
            case FormatTools.UINT16: return "uint16";
            case FormatTools.INT32: return "int32";
            case FormatTools.UINT32: return "uint32";
            case FormatTools.FLOAT: return "float32";
            case FormatTools.DOUBLE: return "float64";
            case FormatTools.BIT: return "bool";
            default: throw new IllegalArgumentException("不支持的像素类型：" + type);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 2) throw new IllegalArgumentException("需要输入路径与元数据输出路径");
        if (!"8.5.0".equals(FormatTools.VERSION))
            throw new IllegalArgumentException("需要 Bio-Formats 8.5.0，实际为 " + FormatTools.VERSION);
        DebugTools.setRootLevel("WARN");
        IMetadata meta = MetadataTools.createOMEXMLMetadata();
        List<Map<String, Object>> result = new ArrayList<>();
        try (ImageReader reader = new ImageReader()) {
            reader.setFlattenedResolutions(false);
            reader.setOriginalMetadataPopulated(false);
            reader.setMetadataStore(meta);
            reader.setId(args[0]);
            List<String> datasetFiles = Arrays.asList(reader.getUsedFiles(false));
            for (int s = 0; s < reader.getSeriesCount(); s++) {
                reader.setSeries(s);
                reader.setResolution(0);
                Map<String, Object> d = new LinkedHashMap<>();
                List<String> warnings = new ArrayList<>();
                int effective = reader.getEffectiveSizeC();
                int samples = reader.getRGBChannelCount();
                int[] shape = {reader.getSizeT(), reader.getSizeC(), reader.getSizeZ(), reader.getSizeY(), reader.getSizeX()};
                if (effective * samples != reader.getSizeC())
                    throw new IllegalArgumentException("有效通道数与样本数不匹配，序列 " + s);
                d.put("index", s);
                String name = meta.getImageName(s);
                d.put("name", name == null || name.isEmpty() ? "序列 " + (s + 1) : name);
                d.put("axes", "TCZYX");
                d.put("shape", shape);
                d.put("shape_tczyx", shape);
                d.put("dtype", dtype(reader.getPixelType()));
                Double[] physical = {micrometers(meta.getPixelsPhysicalSizeX(s)), micrometers(meta.getPixelsPhysicalSizeY(s)), micrometers(meta.getPixelsPhysicalSizeZ(s))};
                boolean calibrated = physical[0] != null && physical[1] != null && (reader.getSizeZ() == 1 || physical[2] != null);
                d.put("physical_size_um", physical);
                d.put("calibration_complete", calibrated);
                d.put("spacing", calibrated ? new Double[]{physical[0], physical[1], physical[2] == null ? 1.0 : physical[2]} : new Double[]{1.0, 1.0, 1.0});
                d.put("unit", calibrated ? "µm" : "px");
                if (!calibrated) warnings.add("所需物理校准不完整（XY 必需，三维还需 Z），间距显示为像素；已知物理长度保留于 physical_size_um");
                else if (physical[2] == null) warnings.add("二维图像未报告 Z 间距，spacing[2]=1 仅为单层占位值，不表示已验证的物理 Z 间距");
                List<String> names = new ArrayList<>();
                String[] colors = {"R", "G", "B", "A"};
                for (int c = 0; c < effective; c++) {
                    String channel = c < meta.getChannelCount(s) ? meta.getChannelName(s, c) : null;
                    if (channel == null || channel.isEmpty()) channel = "通道 " + (c + 1);
                    for (int sample = 0; sample < samples; sample++) {
                        String suffix = samples <= 4 ? colors[sample] : "样本 " + (sample + 1);
                        names.add(samples == 1 ? channel : channel + " / " + suffix);
                    }
                }
                d.put("channel_names", names);
                d.put("warnings", warnings);
                d.put("used_files", Arrays.asList(reader.getSeriesUsedFiles(false)));
                d.put("dataset_used_files", datasetFiles);
                d.put("rgb_samples", samples);
                d.put("effective_channels", effective);
                d.put("is_rgb", reader.isRGB());
                d.put("is_interleaved", reader.isInterleaved());
                d.put("dimension_order", reader.getDimensionOrder());
                d.put("resolution", 0);
                d.put("resolution_count", reader.getResolutionCount());
                d.put("format", reader.getFormat());
                d.put("reader_class", reader.getReader().getClass().getName());
                d.put("calibration_source", "bioformats_reader");
                d.put("backend", "bioformats");
                d.put("bioformats_version", FormatTools.VERSION);
                result.add(d);
            }
        }
        new ObjectMapper().writeValue(new File(args[1]), result);
    }
}
