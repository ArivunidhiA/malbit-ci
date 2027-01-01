"""Formatting for the open-items spreadsheet."""

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


COLORS = {"grey_section": "E6EBF2", "white": "FFFFFF"}
SIZE_BODY = 10
edge = Side(style="thin", color="CDD5E0")
THIN = Border(left=edge, right=edge, top=edge, bottom=edge)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


def fill(color):
    return PatternFill(fill_type="solid", fgColor=color)


class Book:
    body_font = "Arial"

    def __init__(self):
        self.workbook = Workbook()

    def sheet(self, name):
        sheet = self.workbook.active
        sheet.title = name[:31]
        sheet.sheet_view.showGridLines = False
        return sheet

    def title_block(self, sheet, title, subtitle, span):
        for row, value in enumerate((title, subtitle), start=1):
            sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=span)
            cell = sheet.cell(row, 1, value)
            cell.alignment = LEFT
        sheet["A1"].font = Font(name=self.body_font, size=18, bold=True, color="FFFFFF")
        sheet["A1"].fill = fill("24364F")
        sheet["A2"].font = Font(name=self.body_font, size=SIZE_BODY, italic=True)
        sheet.row_dimensions[1].height = 30
        sheet.row_dimensions[2].height = 18
        return 3

    def header_row(self, sheet, row, headers):
        self.data_row(sheet, row, headers, center_cols=range(1, len(headers) + 1),
                      bold_cols=range(1, len(headers) + 1))
        for cell in sheet[row]:
            cell.fill = fill(COLORS["grey_section"])

    def data_row(self, sheet, row, values, center_cols=(), bold_cols=()):
        heights = []
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row, column, value)
            cell.font = Font(name=self.body_font, size=SIZE_BODY, bold=column in bold_cols)
            cell.border = THIN
            cell.alignment = CENTER if column in center_cols else LEFT
            text = str(value or "")
            lines = text.split("\n")
            heights.append(sum(max(1, (len(line) + 39) // 40) for line in lines))
        sheet.row_dimensions[row].height = min(409, 18 * max(heights, default=1))

    def finalize(self, sheet, widths, freeze):
        for index, width in enumerate(widths, start=1):
            sheet.column_dimensions[get_column_letter(index)].width = width
        sheet.freeze_panes = freeze

    def save(self, path):
        self.workbook.save(path)
