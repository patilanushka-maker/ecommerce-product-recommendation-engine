import { Route, Routes } from 'react-router-dom';
import Footer from './components/Footer';
import Navbar from './components/Navbar';
import AboutProject from './pages/AboutProject';
import Home from './pages/Home';
import NotFound from './pages/NotFound';
import ProductDetails from './pages/ProductDetails';
import Products from './pages/Products';
import Recommendations from './pages/Recommendations';
import Users from './pages/Users';

export default function App() {
  return (
    <div className="app-layout">
      <Navbar />
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/products" element={<Products />} />
          <Route path="/products/:itemId" element={<ProductDetails />} />
          <Route path="/recommendations" element={<Recommendations />} />
          <Route path="/users" element={<Users />} />
          <Route path="/about" element={<AboutProject />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
      <Footer />
    </div>
  );
}
