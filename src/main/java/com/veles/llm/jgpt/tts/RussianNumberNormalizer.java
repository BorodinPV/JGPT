package com.veles.llm.jgpt.tts;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.List;
import java.util.Locale;
import java.util.function.Function;
import java.util.regex.MatchResult;
import java.util.regex.Pattern;

/** Verbalizes the numeric forms accepted by the JGPT Russian frontend. */
public final class RussianNumberNormalizer {
    private static final String MONTHS = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря";
    private static final Pattern DATE = pattern("(?<![0-9])([1-9]|[12][0-9]|3[01])\\s+(" + MONTHS
            + ")(?:\\s+([0-9]{4})\\s+(года|год))?(?!\\w)");
    private static final Pattern YEAR = pattern("(?<!\\w)([0-9]{4})\\s+(года|году|годом|год|г\\.)(?!\\w)");
    private static final Pattern TIME = pattern("(?<![0-9:])([01]?[0-9]|2[0-3]):([0-5][0-9])(?![0-9:])");
    private static final Pattern DECIMAL = pattern("(?<![\\w,.:])([-−]?)([0-9]{1,12}),([0-9]{1,6})(?![0-9]|[,.:][0-9])");
    private static final Pattern NUMBER = pattern("(?<![0-9:])[-−]?(?:[0-9]{1,3}(?:[ \\u00a0\\u202f][0-9]{3})+|[0-9]+)(?![0-9:])");
    private static final Pattern GENITIVE = pattern("\\b(?:до|после|из|от|около|свыше|без|с|не более|не менее)\\s+(?:минус\\s+|плюс\\s+)?$");
    private static final Pattern IN = pattern("\\bв\\s+$");
    private static final Pattern FOR = pattern("\\bна\\s+$");
    private static final Pattern TOWARD = pattern("\\bк\\s+$");
    private static final Pattern FEMININE = pattern("^(?:страниц|копе|минут|тонн|словам?\\b)");
    private static final String[] HOURS = {"час", "часа", "часов", "часа"};
    private static final String[] MINUTES = {"минута", "минуты", "минут", "минуты"};
    private static final String[][] FRACTIONS = {
            {"десятая", "десятых", "десятой"}, {"сотая", "сотых", "сотой"},
            {"тысячная", "тысячных", "тысячной"},
            {"десятитысячная", "десятитысячных", "десятитысячной"},
            {"стотысячная", "стотысячных", "стотысячной"}, {"миллионная", "миллионных", "миллионной"}
    };
    private final String[][] cardinal;
    private final String[][] days;
    private final String[][] ordinals;
    private final String[][] magnitudes;

    public RussianNumberNormalizer(Path path) throws IOException {
        var lines = Files.readAllLines(path);
        if (lines.size() != 11037) throw new IOException("Incorrect Russian number word table size");
        cardinal = table(lines, 0, 1000, 4);
        days = table(lines, 1000, 31, 2);
        ordinals = table(lines, 1031, 10_000, 5);
        magnitudes = table(lines, 11031, 6, 3);
    }

    private static String[][] table(List<String> lines, int offset, int rows, int columns) throws IOException {
        String[][] result = new String[rows][];
        for (int i = 0; i < rows; i++) {
            result[i] = lines.get(offset + i).split("\t", -1);
            if (result[i].length != columns) throw new IOException("Malformed number word table");
        }
        return result;
    }

    public String apply(String text) {
        String input = text;
        text = replace(DATE, input, m -> date(input, m));
        String withDates = text;
        text = replace(YEAR, withDates, m -> year(withDates, m));
        String withYears = text;
        text = replace(TIME, withYears, m -> time(withYears, m));
        String withTime = text;
        text = replace(DECIMAL, withTime, m -> decimal(withTime, m));
        String withDecimals = text;
        return replace(NUMBER, withDecimals, m -> number(withDecimals, m));
    }

    private String date(String text, MatchResult m) {
        int day = Integer.parseInt(m.group(1));
        String value = days[day - 1][precedes(FOR, text, m) ? 1 : 0] + " " + m.group(2);
        if (m.group(3) != null) {
            value += " " + ordinals[Integer.parseInt(m.group(3))][m.group(4).equalsIgnoreCase("года") ? 1 : 0]
                    + " " + m.group(4);
        }
        return value;
    }

    private String year(String text, MatchResult m) {
        String unit = m.group(2);
        int grammaticalCase = switch (unit.toLowerCase(Locale.ROOT)) {
            case "год" -> 0;
            case "года" -> 1;
            case "году" -> precedes(TOWARD, text, m) ? 2 : 4;
            case "годом" -> 3;
            default -> -1;
        };
        if (grammaticalCase < 0) {
            grammaticalCase = precedes(IN, text, m) ? 4 : precedes(FOR, text, m) ? 0 : 1;
            unit = grammaticalCase == 4 ? "году" : grammaticalCase == 0 ? "год" : "года";
            String tail = text.substring(m.end()).stripLeading();
            if (tail.isEmpty() || Character.isUpperCase(tail.charAt(0))) unit += ".";
        }
        return ordinals[Integer.parseInt(m.group(1))][grammaticalCase] + " " + unit;
    }

    private String time(String text, MatchResult m) {
        boolean genitive = precedes(GENITIVE, text, m);
        int hours = Integer.parseInt(m.group(1));
        int minutes = Integer.parseInt(m.group(2));
        return spell(hours, genitive, false) + " " + unit(hours, HOURS, genitive)
                + " " + spell(minutes, genitive, true) + " " + unit(minutes, MINUTES, genitive);
    }

    private String decimal(String text, MatchResult m) {
        long whole = Long.parseLong(m.group(2));
        int numerator = Integer.parseInt(m.group(3));
        boolean genitive = precedes(GENITIVE, text, m);
        String wholeUnit = form(whole) == 0 ? genitive ? "целой" : "целая" : "целых";
        int numeratorForm = form(numerator) == 0 ? genitive ? 2 : 0 : 1;
        return (m.group(1).isEmpty() ? "" : "минус ") + spell(whole, genitive, true)
                + " " + wholeUnit + " " + spell(numerator, genitive, true)
                + " " + FRACTIONS[m.group(3).length() - 1][numeratorForm];
    }

    private String number(String text, MatchResult m) {
        String digits = m.group().replaceAll("(?U)\\s", "");
        boolean negative = digits.startsWith("-") || digits.startsWith("−");
        if (negative) digits = digits.substring(1);
        String result;
        if (digits.length() > 12 || digits.length() > 1 && digits.charAt(0) == '0') {
            var out = new StringBuilder();
            for (int i = 0; i < digits.length(); i++) {
                if (i > 0) out.append(' ');
                out.append(cardinal[digits.charAt(i) - '0'][0]);
            }
            result = out.toString();
        } else {
            String tail = text.substring(m.end()).stripLeading();
            boolean feminine = FEMININE.matcher(tail).find() && !tail.startsWith("слов");
            result = spell(Long.parseLong(digits), precedes(GENITIVE, text, m), feminine);
        }
        return (negative ? "минус " : "") + result;
    }

    private String spell(long number, boolean genitive, boolean feminine) {
        int grammaticalCase = genitive ? 1 : 0;
        if (number == 0) return cardinal[0][grammaticalCase * 2 + (feminine ? 1 : 0)];
        var words = new ArrayDeque<String>();
        for (int group = 0; number > 0; group++, number /= 1000) {
            int value = (int) (number % 1000);
            if (value == 0) continue;
            if (group > 0) words.addFirst(magnitudes[(group - 1) * 2 + grammaticalCase][form(value)]);
            words.addFirst(cardinal[value][grammaticalCase * 2 + (feminine || group == 1 ? 1 : 0)]);
        }
        return String.join(" ", words);
    }

    private static int form(long value) {
        long tens = value % 100;
        long ones = value % 10;
        if (tens >= 11 && tens <= 14) return 2;
        if (ones == 1) return 0;
        return ones >= 2 && ones <= 4 ? 1 : 2;
    }

    private static String unit(long number, String[] forms, boolean genitive) {
        int index = form(number);
        return forms[genitive ? index == 0 ? 3 : 2 : index];
    }

    private static boolean precedes(Pattern pattern, String text, MatchResult m) {
        return pattern.matcher(text.substring(0, m.start())).find();
    }

    private static Pattern pattern(String regex) {
        return Pattern.compile(regex, Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);
    }

    private static String replace(Pattern pattern, String input, Function<MatchResult, String> function) {
        return pattern.matcher(input).replaceAll(m -> java.util.regex.Matcher.quoteReplacement(function.apply(m)));
    }
}
