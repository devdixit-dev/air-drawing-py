package local.astra.chess;

import java.nio.ByteBuffer;
import java.util.Arrays;

// Locate a square board by its seven internal file and rank boundaries.
// Keep screen pixels off the UI thread. Only the 22x22 samples per tile
// used by camera.js leave this reader.
final class BoardReader {
    private final int width, height;
    private final int[] columns, rows;
    private final byte[] gray;
    private int left, top, size;
    private final int[] colors = new int[2];
    private final int[] tiles = new int[64];

    BoardReader(int width, int height) {
        this.width = width;
        this.height = height;
        columns = new int[width];
        rows = new int[height];
        gray = new byte[width * height];
    }

    byte[] read(ByteBuffer rgba, int rowStride, int pixelStride) {
        if (pixelStride < 3 || rowStride < width * pixelStride) return null;
        for (int y = 0, i = 0; y < height; y++) {
            int p = rgba.position() + y * rowStride;
            for (int x = 0; x < width; x++, p += pixelStride) {
                gray[i++] = (byte) (((rgba.get(p) & 255) + 2 * (rgba.get(p+1) & 255)
                        + (rgba.get(p+2) & 255)) >> 2);
            }
        }
        if (size == 0 || !checker(left, top, size)) {
            size = 0;
            locate();
        }
        if (size == 0) return null;
        byte[] samples = new byte[64 * 22 * 22];
        int[] offsets = new int[176];
        for (int i = 0; i < offsets.length; i++) {
            offsets[i] = (int) Math.round((i / 22 + .09 + .82 * (i % 22) / 21) * size / 8);
        }
        int i = 0;
        for (int square = 0; square < 64; square++) {
            for (int y = 0; y < 22; y++) {
                int row = (top + offsets[(square / 8) * 22 + y]) * width + left;
                for (int x = 0; x < 22; x++)
                    samples[i++] = gray[row + offsets[(square % 8) * 22 + x]];
            }
        }
        return samples;
    }

    private boolean checker(int x, int y, int span) {
        // Sample both margins of each square and use the median background.
        int[] values = new int[6];
        for (int i = 0; i < 64; i++) {
            int col = i % 8, row = i / 8;
            for (int j = 0; j < values.length; j++) {
                int px = x + (int) ((col + (j % 2 == 0 ? .07 : .93)) * span / 8);
                int py = y + (int) ((row + .28 + .2 * (j / 2)) * span / 8);
                values[j] = gray[py * width + px] & 255;
            }
            Arrays.sort(values);
            tiles[((row + col) % 2) * 32 + i / 2] = values[3];
        }
        Arrays.sort(tiles, 0, 32);
        Arrays.sort(tiles, 32, 64);
        colors[0] = tiles[16];
        colors[1] = tiles[48];
        if (Math.abs(colors[0] - colors[1]) < 16) return false;
        int good = 0;
        for (int i = 0; i < 64; i++)
            if (Math.abs(tiles[i] - colors[i / 32]) < 14) good++;
        return good >= 60;
    }

    private void locate() {
        Arrays.fill(columns, 0);
        Arrays.fill(rows, 0);
        for (int y = 1; y < height; y++) {
            for (int x = 1, i = y * width + 1; x < width; x++, i++) {
                int value = gray[i] & 255;
                if (Math.abs(value - (gray[i-1] & 255)) >= 12) columns[x]++;
                if (Math.abs(value - (gray[i-width] & 255)) >= 12) rows[y]++;
            }
        }
        int[] files = peaks(columns), ranks = peaks(rows);
        int max = Math.min(width, height);
        for (int a : files) {
            for (int b : files) {
                int span = Math.round((b-a) * 4f / 3);
                if (span < Math.max(176, max / 3) || span <= size || span > max + 2) continue;
                span = Math.min(span, max);
                int x = a - Math.round(span / 8f);
                if (x < -2 || x + span > width + 2 || !regular(columns, a, span)) continue;
                x = Math.max(0, Math.min(width - span, x));
                for (int r : ranks) {
                    int y = r - Math.round(span / 8f);
                    if (y < -2 || y + span > height + 2 || !regular(rows, r, span)) continue;
                    y = Math.max(0, Math.min(height - span, y));
                    if (checker(x, y, span)) {
                        left = x;
                        top = y;
                        size = span;
                        break;
                    }
                }
            }
        }
    }

    private static int[] peaks(int[] axis) {
        int[] out = new int[48];
        int n = 0;
        for (int i = 2; i < axis.length - 2; i++) {
            if (axis[i] < 50 || axis[i] < axis[i-1] || axis[i] <= axis[i+1]
                    || axis[i] < axis[i-2] || axis[i] <= axis[i+2]) continue;
            int j = n;
            while (j > 0 && axis[out[j-1]] < axis[i]) {
                if (j < out.length) out[j] = out[j-1];
                j--;
            }
            if (j < out.length) out[j] = i;
            if (n < out.length) n++;
        }
        return Arrays.copyOf(out, n);
    }

    private static boolean regular(int[] axis, int start, int span) {
        int count = 0;
        for (int i = 0; i < 7; i++) {
            int pos = start + Math.round(i * span / 8f);
            int score = 0;
            for (int j = pos-2; j <= pos+2; j++) {
                if (j >= 0 && j < axis.length) score = Math.max(score, axis[j]);
            }
            if (score > span * .33) count++;
        }
        return count >= 6;
    }
}
