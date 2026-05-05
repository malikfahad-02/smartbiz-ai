// ============================================
// SmartBiz AI — Mock Data for All Modules
// ============================================

export const mockInventory = [
  { item_id: 1, item_name: 'Espresso Beans (1kg)', sku: 'CB-ESP-001', quantity: 45, unit_cost: 85000, reorder_level: 20 },
  { item_id: 2, item_name: 'Whole Milk (1L)', sku: 'CB-MLK-002', quantity: 120, unit_cost: 18000, reorder_level: 50 },
  { item_id: 3, item_name: 'Oat Milk (1L)', sku: 'CB-OAT-003', quantity: 35, unit_cost: 32000, reorder_level: 15 },
  { item_id: 4, item_name: 'Vanilla Syrup (750ml)', sku: 'CB-VAN-004', quantity: 28, unit_cost: 45000, reorder_level: 10 },
  { item_id: 5, item_name: 'Caramel Syrup (750ml)', sku: 'CB-CAR-005', quantity: 22, unit_cost: 45000, reorder_level: 10 },
  { item_id: 6, item_name: 'Chocolate Powder (500g)', sku: 'CB-CHO-006', quantity: 18, unit_cost: 55000, reorder_level: 8 },
  { item_id: 7, item_name: 'Paper Cups (12oz) x100', sku: 'CB-CUP-007', quantity: 350, unit_cost: 95000, reorder_level: 100 },
  { item_id: 8, item_name: 'Cup Lids x100', sku: 'CB-LID-008', quantity: 400, unit_cost: 45000, reorder_level: 100 },
  { item_id: 9, item_name: 'Sugar Packets x200', sku: 'CB-SUG-009', quantity: 150, unit_cost: 35000, reorder_level: 50 },
  { item_id: 10, item_name: 'Croissant (frozen) x12', sku: 'CB-CRO-010', quantity: 8, unit_cost: 72000, reorder_level: 5 },
  { item_id: 11, item_name: 'Blueberry Muffin Mix (2kg)', sku: 'CB-MUF-011', quantity: 12, unit_cost: 48000, reorder_level: 5 },
  { item_id: 12, item_name: 'Green Tea Matcha (200g)', sku: 'CB-MAT-012', quantity: 15, unit_cost: 120000, reorder_level: 5 },
  { item_id: 13, item_name: 'Napkins x500', sku: 'CB-NAP-013', quantity: 200, unit_cost: 25000, reorder_level: 80 },
  { item_id: 14, item_name: 'Almond Milk (1L)', sku: 'CB-ALM-014', quantity: 30, unit_cost: 38000, reorder_level: 10 },
  { item_id: 15, item_name: 'Hazelnut Syrup (750ml)', sku: 'CB-HAZ-015', quantity: 14, unit_cost: 47000, reorder_level: 8 },
  { item_id: 16, item_name: 'Whipped Cream Chargers x24', sku: 'CB-WHP-016', quantity: 60, unit_cost: 65000, reorder_level: 20 },
  { item_id: 17, item_name: 'Stirring Sticks x1000', sku: 'CB-STR-017', quantity: 500, unit_cost: 15000, reorder_level: 200 },
  { item_id: 18, item_name: 'Decaf Espresso Beans (1kg)', sku: 'CB-DEC-018', quantity: 10, unit_cost: 95000, reorder_level: 5 },
  { item_id: 19, item_name: 'Cinnamon Powder (250g)', sku: 'CB-CIN-019', quantity: 20, unit_cost: 28000, reorder_level: 8 },
  { item_id: 20, item_name: 'Honey Bottle (500ml)', sku: 'CB-HON-020', quantity: 16, unit_cost: 42000, reorder_level: 6 },
];

export const mockSales = [
  { sale_id: 1, item_id: 1, item_name: 'Espresso Beans (1kg)', customer_name: 'Walk-in Customer', quantity_sold: 2, sale_price: 95000, sale_date: '2026-04-18' },
  { sale_id: 2, item_id: 2, item_name: 'Whole Milk (1L)', customer_name: 'Daily Brew Co.', quantity_sold: 10, sale_price: 22000, sale_date: '2026-04-18' },
  { sale_id: 3, item_id: 10, item_name: 'Croissant (frozen) x12', customer_name: 'Cafe Mocha', quantity_sold: 3, sale_price: 85000, sale_date: '2026-04-17' },
  { sale_id: 4, item_id: 12, item_name: 'Green Tea Matcha (200g)', customer_name: 'Zen Tea House', quantity_sold: 1, sale_price: 145000, sale_date: '2026-04-17' },
  { sale_id: 5, item_id: 4, item_name: 'Vanilla Syrup (750ml)', customer_name: 'Sweet Corner', quantity_sold: 4, sale_price: 52000, sale_date: '2026-04-16' },
  { sale_id: 6, item_id: 7, item_name: 'Paper Cups (12oz) x100', customer_name: 'Walk-in Customer', quantity_sold: 2, sale_price: 110000, sale_date: '2026-04-16' },
  { sale_id: 7, item_id: 6, item_name: 'Chocolate Powder (500g)', customer_name: 'Chocolate Dreams', quantity_sold: 5, sale_price: 65000, sale_date: '2026-04-15' },
  { sale_id: 8, item_id: 3, item_name: 'Oat Milk (1L)', customer_name: 'Green Cafe', quantity_sold: 8, sale_price: 38000, sale_date: '2026-04-15' },
  { sale_id: 9, item_id: 14, item_name: 'Almond Milk (1L)', customer_name: 'Green Cafe', quantity_sold: 6, sale_price: 45000, sale_date: '2026-04-14' },
  { sale_id: 10, item_id: 5, item_name: 'Caramel Syrup (750ml)', customer_name: 'Sweet Corner', quantity_sold: 3, sale_price: 52000, sale_date: '2026-04-14' },
  { sale_id: 11, item_id: 11, item_name: 'Blueberry Muffin Mix (2kg)', customer_name: 'Bakery Plus', quantity_sold: 2, sale_price: 58000, sale_date: '2026-04-13' },
  { sale_id: 12, item_id: 9, item_name: 'Sugar Packets x200', customer_name: 'Walk-in Customer', quantity_sold: 5, sale_price: 40000, sale_date: '2026-04-13' },
  { sale_id: 13, item_id: 1, item_name: 'Espresso Beans (1kg)', customer_name: 'Aroma Lounge', quantity_sold: 4, sale_price: 92000, sale_date: '2026-04-12' },
  { sale_id: 14, item_id: 15, item_name: 'Hazelnut Syrup (750ml)', customer_name: 'Nut House Cafe', quantity_sold: 2, sale_price: 55000, sale_date: '2026-04-12' },
  { sale_id: 15, item_id: 20, item_name: 'Honey Bottle (500ml)', customer_name: 'Walk-in Customer', quantity_sold: 3, sale_price: 50000, sale_date: '2026-04-11' },
];

export const mockFinance = [
  { entry_id: 1, entry_type: 'INCOME', amount: 190000, description: 'Sale: Espresso Beans x2 to Walk-in', entry_date: '2026-04-18' },
  { entry_id: 2, entry_type: 'INCOME', amount: 220000, description: 'Sale: Whole Milk x10 to Daily Brew', entry_date: '2026-04-18' },
  { entry_id: 3, entry_type: 'EXPENSE', amount: 850000, description: 'Purchase: Espresso Beans restock (10kg)', entry_date: '2026-04-18' },
  { entry_id: 4, entry_type: 'INCOME', amount: 255000, description: 'Sale: Croissants x3 to Cafe Mocha', entry_date: '2026-04-17' },
  { entry_id: 5, entry_type: 'EXPENSE', amount: 360000, description: 'Purchase: Whole Milk restock (20L)', entry_date: '2026-04-17' },
  { entry_id: 6, entry_type: 'INCOME', amount: 145000, description: 'Sale: Matcha to Zen Tea House', entry_date: '2026-04-17' },
  { entry_id: 7, entry_type: 'EXPENSE', amount: 125000, description: 'Utility: Electricity bill April', entry_date: '2026-04-16' },
  { entry_id: 8, entry_type: 'INCOME', amount: 208000, description: 'Sale: Vanilla Syrup x4 to Sweet Corner', entry_date: '2026-04-16' },
  { entry_id: 9, entry_type: 'EXPENSE', amount: 450000, description: 'Rent: Monthly shop rental', entry_date: '2026-04-15' },
  { entry_id: 10, entry_type: 'INCOME', amount: 325000, description: 'Sale: Chocolate Powder x5', entry_date: '2026-04-15' },
  { entry_id: 11, entry_type: 'INCOME', amount: 304000, description: 'Sale: Oat Milk x8 to Green Cafe', entry_date: '2026-04-15' },
  { entry_id: 12, entry_type: 'EXPENSE', amount: 95000, description: 'Purchase: Paper cups restock', entry_date: '2026-04-14' },
  { entry_id: 13, entry_type: 'INCOME', amount: 270000, description: 'Sale: Almond Milk x6', entry_date: '2026-04-14' },
  { entry_id: 14, entry_type: 'EXPENSE', amount: 75000, description: 'Maintenance: Coffee machine service', entry_date: '2026-04-13' },
  { entry_id: 15, entry_type: 'INCOME', amount: 368000, description: 'Sale: Espresso Beans x4 to Aroma Lounge', entry_date: '2026-04-12' },
  { entry_id: 16, entry_type: 'EXPENSE', amount: 280000, description: 'Salary advance: Part-time staff', entry_date: '2026-04-12' },
  { entry_id: 17, entry_type: 'INCOME', amount: 150000, description: 'Sale: Honey x3 to Walk-in', entry_date: '2026-04-11' },
  { entry_id: 18, entry_type: 'EXPENSE', amount: 165000, description: 'Purchase: Syrups restock', entry_date: '2026-04-11' },
];

export const mockHR = [
  { employee_id: 1, full_name: 'Ahmad Rizki', department: 'Operations', salary: 5500000, joining_date: '2024-01-15', status: 'Active' },
  { employee_id: 2, full_name: 'Siti Nurhaliza', department: 'Barista', salary: 4200000, joining_date: '2024-03-01', status: 'Active' },
  { employee_id: 3, full_name: 'Budi Santoso', department: 'Barista', salary: 4200000, joining_date: '2024-05-10', status: 'Active' },
  { employee_id: 4, full_name: 'Maya Putri', department: 'Management', salary: 7500000, joining_date: '2023-08-20', status: 'Active' },
  { employee_id: 5, full_name: 'Deni Saputra', department: 'Kitchen', salary: 4000000, joining_date: '2024-07-01', status: 'Active' },
  { employee_id: 6, full_name: 'Rina Wati', department: 'Cashier', salary: 4100000, joining_date: '2024-09-15', status: 'Active' },
  { employee_id: 7, full_name: 'Fajar Nugroho', department: 'Delivery', salary: 3800000, joining_date: '2025-01-10', status: 'Active' },
  { employee_id: 8, full_name: 'Lina Marlina', department: 'Barista', salary: 4200000, joining_date: '2025-02-01', status: 'On Leave' },
  { employee_id: 9, full_name: 'Hendra Wijaya', department: 'Operations', salary: 5000000, joining_date: '2024-11-01', status: 'Active' },
  { employee_id: 10, full_name: 'Dewi Anggraeni', department: 'Management', salary: 7000000, joining_date: '2023-06-15', status: 'Active' },
  { employee_id: 11, full_name: 'Reza Firmansyah', department: 'Barista', salary: 3900000, joining_date: '2025-06-01', status: 'Probation' },
  { employee_id: 12, full_name: 'Anisa Fitri', department: 'Kitchen', salary: 4000000, joining_date: '2025-04-15', status: 'Active' },
];

export const mockOCRResult = {
  store_name: 'KEDAI KOPI NUSANTARA',
  date: '18/04/2026',
  line_items: [
    { product_name: 'ESPRESSO BEANS 1KG', quantity: 5, unit_price: 85000, item_total: 425000 },
    { product_name: 'OAT MILK 1L', quantity: 10, unit_price: 32000, item_total: 320000 },
    { product_name: 'VANILLA SYRUP 750ML', quantity: 4, unit_price: 45000, item_total: 180000 },
    { product_name: 'CROISSANT FROZEN X12', quantity: 2, unit_price: 72000, item_total: 144000 },
  ],
  grand_total: 1069000,
};

export const mockAgentPayload = [
  {
    action: 'INSERT',
    target_table: 'inventory_items',
    data: {
      line_items: [
        { item_name: 'ESPRESSO BEANS 1KG', sku: 'CB-ESP-001', quantity: 5, unit_cost: 85000, reorder_level: 20 },
        { item_name: 'OAT MILK 1L', sku: 'CB-OAT-003', quantity: 10, unit_cost: 32000, reorder_level: 15 },
        { item_name: 'VANILLA SYRUP 750ML', sku: 'CB-VAN-004', quantity: 4, unit_cost: 45000, reorder_level: 10 },
        { item_name: 'CROISSANT FROZEN X12', sku: 'CB-CRO-010', quantity: 2, unit_cost: 72000, reorder_level: 5 },
      ],
    },
  },
  {
    action: 'INSERT',
    target_table: 'finance_entries',
    data: {
      entry_type: 'EXPENSE',
      amount: 1069000,
      description: 'Purchase from KEDAI KOPI NUSANTARA — 4 items',
      entry_date: '2026-04-18',
    },
  },
];

export const mockChatResponses = {
  greeting: {
    intent: 'chat',
    response: "Hello! I'm your SmartBiz AI assistant. I can help you manage inventory, record sales, track finances, and handle HR data. Try asking me things like:\n\n- \"How many espresso beans do we have?\"\n- \"Add 10 cups of oat milk\"\n- \"Show all sales this week\"\n- \"What's our total revenue this month?\"",
  },
  inventory_query: {
    intent: 'read_db',
    response: '| Item | SKU | Quantity | Unit Cost |\n|------|-----|----------|-----------|\n| Espresso Beans (1kg) | CB-ESP-001 | 45 | 85,000 |\n| Whole Milk (1L) | CB-MLK-002 | 120 | 18,000 |\n| Oat Milk (1L) | CB-OAT-003 | 35 | 32,000 |',
    target_table: 'inventory_items',
  },
  add_item: {
    intent: 'modify_db',
    response: 'I\'ll add 10 units of Oat Milk to inventory. Please confirm:',
    target_table: 'inventory_items',
    payload: {
      action: 'INSERT',
      target_table: 'inventory_items',
      data: { item_name: 'Oat Milk (1L)', sku: 'CB-OAT-003', quantity: 10, unit_cost: 32000, reorder_level: 15 },
    },
  },
  sales_query: {
    intent: 'read_db',
    response: '| Sale ID | Item | Customer | Qty | Price | Date |\n|---------|------|----------|-----|-------|------|\n| 1 | Espresso Beans | Walk-in | 2 | 95,000 | Apr 18 |\n| 2 | Whole Milk | Daily Brew | 10 | 22,000 | Apr 18 |',
    target_table: 'sale_records',
  },
  finance_query: {
    intent: 'read_db',
    response: '**Revenue Summary (April 2026)**\n\n| Metric | Amount |\n|--------|--------|\n| Total Income | Rp 2,435,000 |\n| Total Expenses | Rp 2,400,000 |\n| Net Profit | Rp 35,000 |',
    target_table: 'finance_entries',
  },
  default: {
    intent: 'chat',
    response: "I understand your request. Let me help you with that. Could you provide more details about what specific data you'd like me to look up or modify?",
  },
};

export const mockActivities = [
  { id: 1, type: 'receipt', description: 'Receipt processed: KEDAI KOPI NUSANTARA — 4 items', timestamp: '2026-04-18T14:30:00', status: 'success' },
  { id: 2, type: 'inventory', description: 'Inventory updated: +5 Espresso Beans (1kg)', timestamp: '2026-04-18T14:30:00', status: 'success' },
  { id: 3, type: 'finance', description: 'Finance entry: EXPENSE Rp 1,069,000', timestamp: '2026-04-18T14:30:00', status: 'success' },
  { id: 4, type: 'sale', description: 'Sale recorded: Espresso Beans x2 to Walk-in', timestamp: '2026-04-18T13:15:00', status: 'success' },
  { id: 5, type: 'sale', description: 'Sale recorded: Whole Milk x10 to Daily Brew', timestamp: '2026-04-18T12:45:00', status: 'success' },
  { id: 6, type: 'chat', description: 'Chat query: "How many espresso beans?"', timestamp: '2026-04-18T11:20:00', status: 'info' },
  { id: 7, type: 'inventory', description: 'Low stock alert: Croissant (frozen) — 8 remaining', timestamp: '2026-04-18T10:00:00', status: 'warning' },
  { id: 8, type: 'receipt', description: 'Receipt processed: SUPPLIER ABC — 6 items', timestamp: '2026-04-17T16:00:00', status: 'success' },
  { id: 9, type: 'hr', description: 'Employee on leave: Lina Marlina', timestamp: '2026-04-17T09:00:00', status: 'info' },
  { id: 10, type: 'finance', description: 'Monthly rent payment: Rp 450,000', timestamp: '2026-04-15T08:00:00', status: 'warning' },
];

export const mockSalesChartData = [
  { date: 'Apr 12', sales: 478000, orders: 3 },
  { date: 'Apr 13', sales: 316000, orders: 2 },
  { date: 'Apr 14', sales: 426000, orders: 2 },
  { date: 'Apr 15', sales: 629000, orders: 2 },
  { date: 'Apr 16', sales: 428000, orders: 2 },
  { date: 'Apr 17', sales: 400000, orders: 2 },
  { date: 'Apr 18', sales: 410000, orders: 2 },
];

export const mockExpenseCategories = [
  { name: 'Inventory', value: 1470000, color: '#3b82f6' },
  { name: 'Rent', value: 450000, color: '#8b5cf6' },
  { name: 'Utilities', value: 125000, color: '#f59e0b' },
  { name: 'Salaries', value: 280000, color: '#10b981' },
  { name: 'Maintenance', value: 75000, color: '#ef4444' },
];
